# Governance journal

A removal takes served rows out of a table that can hold memory content, at a caller's
request: a delete, a clear, a demote, a redaction, a source, collection or namespace
removal, an erasure, a background retirement. Each one writes a restrictive record to the governance
outbox before its first write, so a restore to a point after the record can take the
same rows out again. A change of a governance table (a grant, a namespace's access, a
revocation, a legal hold and the other tables that decide who reads what and how long rows
stay) writes a record of its effect the same way. This page covers the write rule, the
outbox, the quorum writes, the three classes of delete path, governance field changes and
the guard, the evidence records, the shape with no journal store, the journal store the
outbox drains into, its notes, chain and sealing, the drainer, verification, and what an
erasure leaves in the outbox and the journal. The code is `server/core/governance_journal.py`,
`server/core/governance_fields.py`, `server/core/governance_journal_store.py` and
`server/workers/governance_journal_drainer.py`; the tables of paths and governed fields are
generated in the [governance journal reference](../reference/governance-journal.md).

## The write rule

A removal runs inside `governance_journal.removal(path, ...)`:

1. Its record goes to the outbox first. When the write fails, the removal is refused
   with `BACKEND_UNAVAILABLE` and `reason: "governance_outbox_unavailable"`, which is
   retryable, and nothing is removed. A `memory.delete` that finds only versions its
   caller is not served removes nothing and answers as for a missing key instead, so
   the error does not say such a version exists ([labels](labels.md#one-current-version-per-key)).
2. Its ClickHouse writes then run inside `ch.quorum_writes()` ([quorum
   writes](#quorum-writes)).
3. Under the Postgres memory authority, a removal whose head commits in Postgres
   (`memory.delete`, `memory.delete_version`, `memory.clear`, `memory.demote`,
   `knowledge.delete`, `knowledge.bulk_delete` and the source side of `knowledge.move`)
   writes its record in the head's own transaction (`commit_pending`, called by
   `pg_memory.commit_versions`, `pg_shared.commit` and `pg_documents.commit`), so the
   removal and its record commit together. A block that writes before that commit, or
   makes none, writes the record on its own first (`record_pending`): a `knowledge.delete`
   of a source with no live document, and a `knowledge.bulk_delete` that retires chunks
   of already-deleted or orphaned sources before its tombstones, or names no live
   document. When the block ends with no such commit, or raises, the record is written on
   the way out: a commit may have landed although its caller saw an error, and replaying
   a restrictive record only restricts. A block that knows it removed nothing drops the
   record instead (`removed_nothing`): a `knowledge.delete`, a `knowledge.bulk_delete`
   or the source side of a `knowledge.move` whose tombstone the document store refused
   before writing anything, because the head moved, an erasure removed the document, a
   legal hold was placed since the call's check or the holds could not be read; a
   `memory.demote` that found no live head; a `memory.delete_version` whose tombstone was
   refused and whose reconciliation of the key, inside the same removal, found it moved
   on or erased. A tombstone that reconciliation writes commits the record. A row per
   record id is kept, so a record written twice is stored once. A failed write on the way
   out never hides the block's own error.

A handler that reads before it writes enters its removal once the read found something to
remove and its preconditions held, so a refused removal writes no record:
`knowledge.delete` of a missing source, with a conflict on its revision, refused by the
document rules or under a legal hold; `knowledge.bulk_delete` refused by the rules or a
hold; `namespace.delete` of a held namespace, whose hold check and record both run under
the lock a hold's placement takes; a branch of `code.repo.remove` or
`code.repo.remove_all` that cannot be retired, is under a legal hold or is too close to
the call's write deadline, since each branch records its own removal under the same
locks once those checks pass; a ClickHouse `memory.demote` of a key with no live shared
row and a ClickHouse blacklist sweep that matched nothing. A connected account's stop
records once the stop is allowed, before its fence moves and before its row and its
sources stop. A directory's delete of an owner records the removal of the owner's source
worker accounts, enrollment challenges, reader links and worker source rows
(`source_worker.owner_delete`) once the owner is found revoked, before a worker is asked
to delete a token and before a row goes: the record is filed on the org and names the
owner and the revocation's cutoff, which are what the deletes take. `loom reconcile`
records it again for each owner whose rows it deletes after a Postgres restore, since the
outbox was restored with those rows. A removal whose read runs inside its own write
records even when it finds nothing: a working-memory block delete, a blacklist sweep's
Postgres pages and the delete of a revoked owner's source worker rows, which records for
an owner that holds none. An allowed `knowledge.bulk_delete` records every source it
names, found or not. Replaying such a record removes nothing.

The identity columns of a record name the scope the removal was asked for. A
`memory.clear` stores `*` on each open axis, in its body and its identity columns alike:
the agent or user axis when it clears every agent or every user, and always the session
axis, since it clears every session's rows. `-` is the value of a row with no agent, user
or session.

A record body holds ids, offsets, filters and org-salted person hashes, never memory or
document text: `canonical` refuses a `content`, `text`, `title`, `summary`, `query` or
`prompt` key at any depth, a list of more than 500 items and a body over 16 KB. A removal
over a long list writes one record per page of at most 200 ids, fewer when long names
would take the page over 16 KB (`paged`). A document is named by
the SHA-256 of its address. A free-text value is recorded as given up to its bound as
JSON, else by its SHA-256 and length (`text_field`): a blacklist pattern up to 4 KB, which
the pattern's row keeps whole. An erasure's request (`erasure.request`) may pass the body
bound (`BODY_BOUNDS`): it keeps its scope whole up to 1,032,192 bytes of JSON, 1 MiB less
the 16 KB the rest of its body stays under, so a replay after a restore runs it again. A
speaker scope selecting one label in a document takes the document's address and 76
bytes, so one that selects in each of the 5,000 documents its wire contract allows fits
while their addresses average up to 130 characters. A longer scope is recorded by its
digest, the erasure ledger keeps it, and a replay lists its erasure for the operator. An
erasure's record has the id `uuid5(OUTBOX_NS, "erasure:" + erasure_id)`, the same for
every run of its saga, and names the requester, which the journal seals, and the urgency,
so an erasure a restore took back before it completed resumes under both.
It is also the id of the record `loom reconcile` writes before it runs an erasure again
or requeues it. The record of a `memory.delete_version` that withdraws its version
(`withdraw_version`) says so in its body (`withdrawn: true`), since that removal refuses
no text; a delete's body holds no such key.
A run again of an abandoned erasure under the Postgres authority
(`loom erasure-re-verify --resume`) writes the erasure's record under the erasure's record
id too, before the run's first write.

`committed_at` is the store's clock, never the server's: ClickHouse's `now64(6)` or
Postgres's `clock_timestamp()`.

## The outbox

The outbox follows the memory authority, whatever table a removal touches:

| Memory authority | Outbox                                                                 |
| ---------------- | ---------------------------------------------------------------------- |
| ClickHouse       | `loom.governance_outbox`, a `MergeTree` by `(committed_at, record_id)` |
| Postgres         | Postgres `loom.governance_outbox`, keyed by `(org, record_id)`         |

The ClickHouse table is partitioned by day and takes no TTL, mutation or lightweight delete,
so rows leave only as whole day partitions; an org's deletion keeps its rows (build N-1's
excepted, see [rolling upgrades](#rolling-upgrades)). The [drainer](#the-drainer) copies
each row into the journal store and drops a day once it ended 8 days ago and the journal
holds each of its rows. The default store (`''`) is on wherever originals go to the document
bucket or Postgres holds live memory, so those deployments write rows from the upgrade on,
with nothing set: one row per removal (one per page of ids), of some 200 bytes plus a body
of ids, usually under 1 KB. A deployment that serves ten removals a second adds under a
million rows, a few hundred MB before compression, a day.

`record_id` (a fresh id for each record, or `stable_record_id` for a removal that may be
recorded again and for an evidence record), `kind`, `effect` (`restrictive` for a removal),
`filed_on` (`namespace`, `org` or `deployment`), `change_id` (the request id), `actor`,
`config_generation` (the configuration generation a change the deployment's configuration
made applied, inside `governance_journal.configuration`; empty for any other change) and
the identity columns `agent`, `user_id` and `session_id` sit beside `body`.

## Quorum writes

Inside `ch.quorum_writes()`:

- Each insert is a quorum insert: `insert_quorum = 'auto'`,
  `insert_quorum_parallel = 1` and `insert_quorum_timeout = 35000`, unless its caller set
  its own `insert_quorum`. The wait ends past Keeper's default session timeout, by when a
  replica that died without a clean shutdown has lost its active node. Parallel quorum
  inserts let two removals write one table at once.
- An insert refused with `TOO_FEW_LIVE_REPLICAS` (285), `UNKNOWN_STATUS_OF_INSERT` (319) or
  `TIMEOUT_EXCEEDED` (159) is retried once with `insert_quorum` set to the active replica
  count `system.replicas` reports, the same block under the same deduplication token. A
  second failure raises.
- A mutation sent with `mutations_sync = 2` that raises `UNFINISHED` (341) because some
  replicas are inactive answers as done: every active replica applied it, and the
  replicated log carries it to the inactive one when it returns. One warning per table a
  minute names the table and no replica. Any other `UNFINISHED` raises, and so does this
  one outside the scope.

## Three classes of delete path

Every path that deletes from a content table (the erasure census's `content_tables()`)
has an entry in `governance_journal.REMOVAL_PATHS`:

- **removal**: records before its first write, its kind is its path id. A removal that
  only calls another one names it in `through` and records nothing itself:
  `conversation.delete` opens a session erasure, `namespace.gc` erases idle bench
  namespaces through erasure requests, and `tracker.source.remove` removes each of its
  namespaces through `namespace.delete`.
- **replace**: a newer row serves in the removed row's place, so a restore keeps the
  version the recovery point held (a re-ingest, a move's source key, a consolidation's
  members).
- **housekeeping**: no reader is served the rows, or a recorded removal already reached
  them (purges, settled queues, retention sweeps, a cascade of a recorded removal).

A replace or housekeeping path runs inside `not_journalled(path)`, around its delete calls
or the worker pass that makes them, and an erasure saga's steps run inside
`journalled_by("erasure.request")`, as do the runners and the index rebuild that finish an
erasure's documents once their legal hold is released (`hold_waits.run_released`).
So do the steps of an erasure `loom reconcile` runs again (`replay._run_steps`), the
checks `loom erasure-re-verify --completed-since` makes of a completed erasure
(`hygiene._re_verify_completed`) and the deletes of the cached answers a speaker erasure
drops (`speaker_saga.drop_answer_caches`). The
check a `memory.delete_version` owes after its tombstone runs inside
`journalled_by("memory.delete_version")` when a retry or the `delete_version_check` worker
runs it, outside the delete's own removal: the tombstone it writes again, the copy it
writes back above the tombstone, what it retires and its done row are then quorum writes
on the path of the record the delete's first call wrote.
`tests/unit/test_governance_removal_paths.py` finds
each function that deletes from a content table: through its own statements, the string
constants it names (its module's or imported ones, f-strings and tuples of table names
included), or a delete helper it calls with the table, as `redaction.delete_by_key`
takes one, or with the table's name where the helper's statement writes `loom.` before
it. A statement's `$n` or `{name:Type}` parameters say which store it runs on.
The test fails until the function's `DELETE_SITES` entry maps it to a path whose tables
hold every table it deletes from, and fails for a path that no `removal`,
`not_journalled` or `journalled_by` call names.

The scan does not follow a loop over a tuple of tables built at import, as the authority
migration's deletes are, so `tests/unit/test_authority_mover.py` and
`tests/unit/test_authority_copy.py` check the tables of the journal path each of them runs
inside: a scope's copy (`authority_mover.copy_scope`) runs on `authority.move` and a
namespace's removal from the pre-copy (`authority_copy._forget`) on `authority.copy_forget`,
the two paths naming exactly the tables they delete, `authority_copy.SCOPE_TABLES`, and an
org's removal from it (`authority_copy.forget_org`) on `org.delete`, whose tables are every
content table. `loom authority migrate --abort` empties the whole copy
(`authority_mover.abort`) on `authority.abort`; its tables are written out in
`authority_mover.ABORT_TABLES`, a tuple the scan follows. The whole-only deletes of a
document purge (`document_purge._whole_only`) are held to `knowledge.document_purge`'s
tables by the strict-guard cases in `tests/unit/test_document_purge_store.py`, and
`tests/unit/test_document_purge_coverage.py` fails for a content table of the purge's own
list, `document_purge.PURGED_TABLES`, that the path's tables leave out. A delete function
two paths reach has one `DELETE_SITES` entry: the deletes of originals that the
`document_blob_gc` sweep shares with the purge (`blobs.delete`, `pg_blobs.delete`,
`pg_blobs.delete_uploads`) are mapped to the purge's path and held to `knowledge.blob_gc`'s
tables by the strict-guard cases in `tests/unit/test_document_blob_gc.py`. The tombstone
purge of the `knowledge_retired_purge` pass (`document_purge.purge_page`, whose table is a
loop variable), the turn-map delete the pass shares with a move's take-back
(`discussion_turns.delete_revisions`, mapped to `knowledge.reingest`) and the postings
delete it reaches through `chunk_terms.delete_versions` (`chunk_terms.delete_version_ids`,
mapped to `knowledge.chunk_terms`, the path of the postings pass that calls it directly)
are held to `knowledge.retired_purge`'s tables by the strict-guard cases in
`tests/unit/test_retired_purge.py`. An erasure step function that a worker pass
calls outside a saga, which the scan maps to `erasure.request`, is held to its pass's path
the same way: a vector index build's partition drop (`steps_index_vectors._drop_partitions`)
and its sweep's delete of a build row with no method row
(`steps_ledgers.delete_index_build_row`) to `vector_index.build` in
`tests/unit/test_vector_index_worker.py`, and the postings
pass's delete after a reset (`steps_memory.delete_namespace_chunk_terms`) to
`knowledge.chunk_terms` in `tests/unit/test_chunk_terms_worker.py`. The account delete that
an owner's deletion shares with a namespace erasure and an org's deletion
(`pg_mcp_worker_enrollment.delete_accounts`, mapped to `erasure.request`) is held to
`source_worker.owner_delete`'s tables by the strict-guard cases in
`tests/unit/test_connected_account_contracts.py`. The index reset of a provider rebuild
(`provider_index.reset_derived_index`) empties each index table and its staging table
(`vector_index_ddl.INDEX_TABLES`) in a loop the scan does not follow, so the scan reads
only its catalogue index: a strict-guard case in
`tests/unit/test_provider_rebuild_inventory.py` holds all five tables to
`provider.index_reset`'s.

The graph deletes of a decision purge (`decision_purge.delete_graph`, whose table arrives in
the caller's pair) are held to `decision.purge`'s tables by
`tests/unit/test_decision_purge_coverage.py` and the strict-guard case in
`tests/unit/test_decision_purge.py`. The decision cascade's tombstone of a head retires what
the row derived inside `decision.cascade`: a writer can store a procedure under a mined
decision's key, since `memory.set` keeps the key's memory id and takes the caller's type and
the cascade reads heads by identity, and such a head's run ledger goes with it
(`lifecycle.delete_procedure_runs_by_key`, mapped to `memory.delete`), held to
`decision.cascade`'s table by the strict-guard case in
`tests/unit/test_decision_cascade_legs.py`. The twin purge's delete
(`prefix_twin.purge_twin`, whose table the vector-table map names) is held to
`code.twin_purge` by the strict-guard case in `tests/unit/test_code_twin_purge.py`.

## Governance field changes

Every write of a governance table runs through `governance_journal.governed_write(table,
rows, write)`, which compares the stored row of each key with the row the write commits.
A column the committed row omits is compared as what the insert commits: its DEFAULT,
which the table's `TABLE_KEYS` entry names when it is not the type's empty value, and
which the Postgres heads commit as ClickHouse does. A new row reads any other column it
omits as its rule's default.
The inventory in `governance_fields.py` names every column of the 22 governance tables:
a **governed** field carries a rule that gives a change its effect, an **ordinary** one
the reason no access or retention reads it. `classify` returns the changed governed fields
by effect:

- a **restrictive** record (access or retention narrowed) is written before the write, as
  a removal's is, and the write runs as quorum writes. A refused record refuses the write
  with nothing changed;
- a **widening** record is written after the write returns, or in the transaction of the
  Postgres connection the caller passes, under a savepoint so that a refused insert does not
  abort that transaction. A widening record that fails, refused by the outbox or by the body
  bounds, leaves the change in place and is counted (`FAILED["widening_after_write"]`): the
  record it lacks is the audit event of a widening, which a restore never replays;
- a write that changes both writes both, and an ordinary change writes none.

Under the Postgres authority a caller whose Postgres write refuses text Postgres cannot
store (a NUL character or a lone surrogate, a 422) runs that refusal before
`governed_write`, so no restrictive record names a change that never commits. A write whose
record goes in the write's own transaction (`pg_conn`) needs no early refusal: the refusal
rolls the record back with the change. ClickHouse stores such text, so ClickHouse-only has
no such refusal.

One record covers one effect of one write in one filing place. Its body is always
`{"write_id": "...", "rows": [{"key": {...}, "fields": {...}}, ...]}`. `write_id` is an id
each `governed_write` call draws and every record of that write carries, so a restore tells
the writes apart: the request id cannot, since a caller may send one `X-Request-Id` on every
call. `rows` holds one entry per changed row, naming the row's key and each changed field,
with the old and new value (a `presence` rule records only whether the field is set), and a
set difference only the members whose change has the record's effect. A collection moved to
a parent whose reach some subjects lose and others gain records its detach as the
restrictive part, which leaves the collection its own grants alone, and its attach under
the new parent as the widening part.
A body stays within the outbox's bounds by construction: a change too large for one body
is paged across records, each long member list in pages of its own, a row record carries a
long value (a person erasure's selection, say) as its SHA-256 and length, and so does a
field for an old or new value over `TEXT_RECORD_MAX` bytes of JSON or one that holds a
content key (`<part>_sha256`, `<part>_length`). Text with no UTF-8 form (a lone surrogate)
is written as its JSON escape, as a control character is. A rule files its record on the
row's namespace, its org or the deployment, and names the op or route that makes the change
again. The comparison of a new row is
against the columns' defaults, and records only what the row widens: a new private
namespace records nothing. A removed row records only what it restricts. A table whose
row itself grants or refuses (a legal hold, a revocation, an org admin, an invitation, a
source rule, a speaker suppression) has a rule for the row, which a created or removed
row records alone. A person erasure's keep-out entry carries its write-once columns and
the hashes of the documents it holds back (`added_sha256`) in its row record; a later
version of the entry without one of those hashes lets that document back, a widening of
that hash alone. A row whose key marks it as another kind of row takes that kind's rules
(`ROW_KINDS`): a source's over-cap row in `loom.knowledge_group_members`, group `''`,
names the readers its group entries no longer admit, so the row and a reader it adds
restrict, with the readers in a new row's record, and a reader it drops or its tombstone
widens, the reverse of a group's row ([access lists](access-lists.md#identity-stream)).
A limit with no value is the unlimited end, and so is 0 where the limit reads it as
none (a namespace's cost caps and retention, a memories or documents quota);
a repository quota's 0 holds the org to no index, the tightest end. Two values a rule
cannot compare (a value of the wrong type, an override with no value in force to compare
with) record both effects, as does a value a `per_value` rule lists as `both` (a namespace's
`inherit` join policy, which its org's policy resolves). A value a `per_value` rule does not
list is a classification error: that field records nothing and the guard counts the value,
so the change that first writes a value of a governed field lists it with its effect. A
limit of several parts, a rate limit's capacity and rate, has each part's effect. A grant's
role counts only while the grant is live, an invitation's while it is open and a source
rule only for the rule kinds that exclude content: a field that stops counting restricts,
and one that starts widens. A runtime override is compared with the value in force without
it, which its route passes (`default`), so a first override or a clear records only what it
changes against that value.

Every write of a namespace's directory row, from an op, a route, a worker or a command,
goes through `server.auth.namespace_rows.write`, which writes the rows whole under either
authority inside `governed_write`. It sits beside `authz.identity_write` in the auth
package: a store module may import neither the auth package nor another plane's store, and
the identity, tracker and code planes, the sign-up paths and the CLI all write the row.

The stored rows are read at sequential consistency, from the Postgres head where one holds
the table, and only when a journal store is configured: without one nothing reads them and
nothing is recorded. A caller that holds the rows it just read passes them (`stored`), a
table whose Postgres head keys its rows apart from its ClickHouse table passes the reader
of its own head, and an in-place update passes the columns it sets (`sets`) and the keys.
Under the Postgres authority `stored_rows` refuses such a table: its ClickHouse rows are
not the head, and a narrowing compared with them could record nothing.

### Governed settings

A runtime override of a setting is ordinary unless `GOVERNED_SETTINGS` gives the setting a
rule, and the [reference](../reference/governance-journal.md#governed-fields) lists each
with its effect. Lowering `knowledge_source_permission_lag_max_seconds` restricts, since a
mirrored source's access lists are then trusted for less time after they were read, and
raising it widens. A rule may name a setting the catalog does not define yet:
`PENDING_SETTINGS` lists each such key with what adds it. The unit test fails for a governed
key in neither the catalog nor `PENDING_SETTINGS`, and for a listed key the catalog
defines, so the change that adds the setting takes its key out and its rule applies from
that change on.

## The guard

The ClickHouse client and the Postgres statement logger show every write to the guard,
which counts a write to a governance table outside `governed_write`, a removal from a
content table outside its removal path, and a field the inventory does not classify (one
missing from both lists, a write-once column changed in place, or a `per_value` field given
a value its rule does not list, which the entry names). It never refuses in
production, since a refused revocation would leave access open. It logs the first of each
at ERROR with the code site, request ID and a registered table name or `<unknown>`.
The `governance_journal_bypass` check in `ops.health` gives a platform admin the full
entries, including unclassified fields and values. The count is the answering process's own,
since it started: a bypass in a separate workers process or on another replica shows in
that process's answer alone. The integration suite fails when the server reports any, or
does not answer the check (`governance_bypass_none`), and the unit suite fails a
ClickHouse write site that runs outside `governed_write`
(`tests/unit/test_governance_write_sites.py`).

The two scopes are kept apart. A governance table is covered inside `governed_write` of
that table, inside `ungoverned`, and inside a removal path that names it
(`PathRule.governance`: an erasure, an org deletion and the erasure fence, whose writes
reach governance rows under their own record). A removal that deletes rows of one
governance table names it among its tables and records before the delete: the erasure of
a stopped connected account's owner (`connected_account.remove`) and the delete of a
revoked owner's source worker rows (`source_worker.owner_delete`) each delete
`loom.knowledge_sources` rows under their own record. A path over every content table
covers removals from the erasure census's tables and no governance write.

`ungoverned(reason)` writes governance rows with no record when the write changes no value:
a one-time step that copies rows between stores, a mirror of a Postgres head, a recorded
legal hold a reconcile inserts into ClickHouse as recorded, the deletion of revocations
and invitations past their expiry. It covers governance tables
only: an instance import, which lands another instance's rows as its export held them,
runs inside both `ungoverned` and the `instance.import` housekeeping path.

The guard sees a removal by its statement (a delete, a truncate, a dropped partition) and
by the tombstone rows `TOMBSTONES` names: a document version stamped superseded. A
memory's tombstone or redaction is a version row that the memory write path writes for
several reasons (a delete or a redaction, and also a merge of duplicates, a resolved
conflict, a blacklist sweep, a decision's cascade), and its row does not say which, so the
guard leaves memory version rows out. Memory deletes and redactions record through
`removal()` on their paths (`memory.delete`, `memory.redact` and the others in
`REMOVAL_PATHS`).

On Postgres the guard is shown the statements of pooled connections, and reads a removal
from a `DELETE FROM` or a `TRUNCATE` among them. It does not observe a statement on a
dedicated connection (`pg.dedicated`), such as a take-back's delete of a head and its
delivery (`pg_documents.drop_version`), nor a `DROP TABLE`, such as the journal's partition
drop (`pg_journal.drop_past`): a path's tables name what those delete, and no count checks
it.

The guard counts a tombstone row only on a table whose stamp only deletes write. The
other content tables that stamp `tombstoned_at`, `deleted` or `is_deleted` (the code index
tables, the conversation tables, the document side tables `document_anchors`,
`document_links`, `document_link_targets`, `document_open_marks` and `document_parses`,
memory's derived tables, tasks, coverage watches and knowledge mirrors) are left out as
memory version rows are: passes that remove nothing a reader is owed write the stamp too,
such as a code re-index or summary rebuild retiring a row it replaces, or a document mark
that closes or moves, and the row does not say which. Their removals record through
`removal()` on their paths, and the guard sees their deletes by statement.

## Evidence records

Four record kinds change nothing and are kept as evidence
(`governance_journal.EVIDENCE_KINDS`): the journal holds them beside the removals, so a
copy of it can be checked against what the stores hold. Each is `restrictive`, since it
widens nothing, and a restore never applies one. Each has an id derived from what it
records (`stable_record_id`), so every attempt at it writes the same id, and the journal
keeps the first record written under it; `evidence_change` builds each one.

| Kind                 | Written by                                                                                                              | Filed on                      | Body                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              | Order                                                                                                                                                                                        |
| -------------------- | ----------------------------------------------------------------------------------------------------------------------- | ----------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `audit.checkpoint`   | the audit verifier's checkpoint leg ([audit](../features/observability/audit.md#checkpoints-in-the-governance-journal)) | the deployment                | the window as epoch seconds and its checkpoint row: counts, digests, hashes, the signed note and its key id                                                                                                                                                                                                                                                                                                                                                                                                                                       | after the checkpoint row; the next run hands a record the outbox refused                                                                                                                     |
| `compliance.export`  | an evidence pack's stream ([evidence pack](../features/observability/evidence-pack.md#exporting))                       | the org                       | the export id, the window, the sections, the manifest's SHA-256 and the key id                                                                                                                                                                                                                                                                                                                                                                                                                                                                    | before `manifest.json`, naming the manifest whether or not the pack then completes: the export row, `done` or `failed`, says which; a refused record stops the pack (`evidence_unavailable`) |
| `erasure.receipt`    | an erasure saga that completes                                                                                          | where its request's record is | the erasure id, scope type, requester (sealed), urgency, request and completion times, the steps completed, the residue, the mirror mark and the stores reached                                                                                                                                                                                                                                                                                                                                                                                   | before the completed ledger row; a refused record leaves the saga `in_progress`, its attempt given back, for the recovery worker                                                             |
| `restore.reconciled` | an applied `loom reconcile` other than a `--journal-read-only` drill, at its end                                        | the deployment                | a run id, the store restored with its point, how many erasures it listed to run again, open erasures it left to the recovery worker and redactions it listed (none when it stopped before listing them; with no other store, those of the journal), how many of those, the journal's records it made again and the index reset did not complete, whether every step completed, the journal head the run verified (none when it read no journal), when the run ended, and the audit key's note over the run, its point and its end with the key id | last, however a run past its refusals ends: after a step that failed, stopped the run or raised too; a refused record fails the run                                                          |

An erasure's receipt follows its request's record (`erasure:` + id) under the id
`uuid5(OUTBOX_NS, "erasure.receipt:" + erasure_id)`, and names the actor of the
completed row. It carries the requester, which the journal seals under the month's data
key as it seals the actor, so a replay after a restore that lost the ledger row runs the
erasure again under its own requester; it leaves out the reference, free text the ledger
row keeps. A requester over 4 KB of JSON goes by its SHA-256 and length, sealed too, in
the receipt as in the request's record, so neither body passes its bound, and a replay
runs that erasure under the reconcile's actor. Each store reached is `[store, rows,
residue]`: the ledger row's `copies_reached` without its steps, notes and times, which
keeps a namespace scope's every census table within a record body's bound. The stores and
the residue are null when the census left a store uncounted. A run that writes the receipt
and stops before its completed row leaves its own receipt: the run that completes the
erasure later writes the same id, so the receipt keeps the first run's completion time,
steps and counts, a time that can be earlier than the ledger row's and the
`erasure.completed` audit row's. A replay after a restore completes an erasure without a
second receipt.

Two readers check the evidence records against the stores. `loom compliance verify-chain`
matches each checkpoint row against the journal's latest `audit.checkpoint` record of its
window, and takes a window sealed again as restored only when a `restore.reconciled`
record lies between its records whose earliest point precedes the earlier record's
commit and whose run ended after it, so that the restore may have taken back the earlier
row. A row of an earlier record is restored only when such a record lies after the
latest one: a later restore brought it back
([verifying the audit log](../operations/backup-and-recovery.md#verifying-the-audit-log-after-a-restore)).
The outbox takes a record from any writer, under the ClickHouse authority anyone who can
write ClickHouse, so verify-chain relies on a restore record only when its note verifies
under the journal's key history, by a key trusted at the record's seq, over the run id,
the earliest point and the run's end the body names. The audit key's private part is
sealed outside the outbox, so such a writer can neither hand the journal a restore that
excuses a checkpoint row it deleted or rewrote, nor make a copy of a past restore's record
excuse a window recorded after that run ended. A run whose audit key does not sign writes
its record without a note, and verify-chain takes no window sealed again after it as
restored. A signed record of a later run excuses only the windows sealed again after it,
so the run asks for `loom reconcile --apply` again before the deployment starts when a
store did not answer. A key the history does not list yet, or marks rotated for
compromise, signs only once the drainer records a rotation, with the deployment running,
so the windows sealed again before the next signed record read `journal_rewrite`. A row
waits for its record only while the outbox holds that record, its kind and body the
row's, under an id the journal does not hold yet, committed no earlier than the journal
head's commit less ten hold-backs. The drainer reads the outbox again from its watermark
less ten hold-backs, and its watermark is at or after the head's commit. The outbox keeps
a row until the journal holds its whole day, and the drainer appends an older row only
when that day leaves, so a row of another kind or body under the id, one the drainer
would drop, or a backdated one defers no match. verify-chain reads the journal's head
after asking it which of those ids it holds and before reading its key history, and
verifies the journal to that head, so a record the drainer appends meanwhile neither
reads `journal_missing` nor fails under a rotation the history does not list. A record of
a window with no row, committed after the rows were read, is left out until the next run.
`loom reconcile` joins each `erasure.request` it makes again with its `erasure.receipt`
([below](#replay-after-a-restore)). The restore mark is written at the end of the run
rather than before its outbox drain: its counts are known only then, and the outbox rows
the drain appends predate the restore, so the mark follows them in the journal and
precedes every checkpoint the audit verifier seals again once the workers start. A drill
run with `--journal-read-only` writes none.

Only the outbox must take a record: with the journal store down, the checkpoint leg,
the export and the saga go on, and their records wait in the outbox.

## No journal store

`governance_journal_store` names the journal's store: `bucket` (needs
`document_object_store = s3`), `postgres` (needs the Postgres authority), or `''`, which
picks the bucket when originals go to S3, else Postgres under the Postgres authority,
else none. A store the deployment lacks stops the process at startup. With none, no
outbox row is written, and the write rule holds all the same: a removal's ClickHouse
writes are quorum writes. Readiness lists the `governance_journal` check as failing, not
required, since the recovery target is not met ([verification](#verification)).

## The journal store

The outbox lives in the deployment's own databases, so a restore of one takes it back
with the rows. The journal is the copy that survives: a signed, append-only sequence of
notes on the document bucket or in Postgres, outside ClickHouse's failure domain
(`governance_journal_failure_domain` declares where; see [the store's
setup](../operations/backup-and-recovery.md#governance-journal-store)).

On the bucket, beside the originals' root, under `<document_s3_prefix>-governance-journal/`,
so no walk of the originals lists it:

| Key                      | Holds                                                                                                                 |
| ------------------------ | --------------------------------------------------------------------------------------------------------------------- |
| `seq/<n>`                | the n-th object: up to 64 consecutive notes, its header naming the first one's seq, under compliance-mode object lock |
| `id/<record id>`         | the record's seq, under the same lock: whether the journal holds a record                                             |
| `control/<seq>-<object>` | one marker per genesis, coverage and rotation record, so the key history is read by listing                           |
| `keys/data/<YYYY-MM>`    | the month's data key, sealed under the sealing root, outside the lock                                                 |
| `probe/<id>`             | a ping's write, deleted after it                                                                                      |

Each object is written once with create-if-absent (`If-None-Match: *`), so two writers
cannot both take object `n`: the loser reads the head again and appends after it, writing
the markers of each object it reads on the way, since their writer may have died before
writing them. An object's header names its first seq and the latest `committed_at` of any
record up to its last, which is the drainer's watermark. The first ping of a process checks
that the bucket refuses a second create-if-absent write. A writer killed between the
objects and the markers leaves markers missing; the drainer repairs the last two objects'
markers when it takes the lease. The head is found by an exponential probe over object
numbers and a bisection, then cached, as are the last objects read and the first seq of up
to 4,096 objects.

A month's data key is the one object written over in place: `loom secrets reseal` seals it
again under the current root only while it is still the version read (`If-Match`), then
deletes its earlier versions, and `--check-open` reads each.

In Postgres, `loom.governance_journal` holds one row per note (`seq`, `record_id` unique,
`kind`, `committed_at`, `appended_at`, `key_id`, the hashes and the note), appended in one
transaction under a lock on `loom.governance_journal_head`; `loom.governance_journal_keys`
holds the month data keys, which `loom secrets reseal` reseals with the other stored values
and `loom backup run` deletes once no restorable backup needs them ([sealing](#sealing)).
Triggers refuse every update, delete and truncate of the journal, and the server's role holds
only `SELECT` and `INSERT` on the journal table once its ownership moves to another role
([setup](../operations/backup-and-recovery.md#governance-journal-store)). The chain ends at
the journal's last row, never where the head row says, since the server's role may update
that row: a head row that disagrees with the last row fails verification (`gap`), each
drainer pass and the health check. One statement reads both, so an append that commits
beside the check never shows as a moved head row. A Postgres store covers ClickHouse
restores only: a restore of that Postgres takes its journal back too.

## Notes and the chain

Each record is a note in the signed-note format, signed by the deployment's
[audit key](security.md#audit-key), as an audit checkpoint is:

```text
loom/governance-journal/<deployment id>
seq <n>
prev <base64 of SHA-256 over record n-1's note; 32 zero bytes for record 1>
appended_at <RFC 3339 UTC, microseconds>
record <canonical JSON, one line>

— loom.audit <base64 of key hash and signature>
```

`seq` is contiguous from 1 and `prev` chains each note to the one before, so a removed,
reordered or altered note breaks the chain at that seq. The record is the outbox row, its
body parsed. Three control kinds hold no person data:

- `genesis`, record 1: the coverage start (the outbox store's clock when every live
  replica runs the outbox migration), the store, the failure domain, every audit key with
  the one that signs from here on, and the store the deployment journalled to before
  (`previous_store`: its kind, last seq and that record's hash), when the deployment can
  open the other store and it holds a journal;
- `coverage`: a migration that brought governed fields, appended once every live replica
  runs it, with the fields it covers;
- `rotation`: a new audit key from the record it is appended at, signed by the key it
  replaces and the new one. A key the history already names is never rotated to again.

## Sealing

The person fields of a record (actor, user and subject ids, emails, an erasure's or a
source rule's requester, scope values, a blacklist pattern and the org-salted person hashes,
at any depth of the body) are sealed before signing: each value becomes
`s1:<YYYY-MM>:<base64url of nonce and AES-256-GCM ciphertext>`, bound to the record id and
the field's name, under the data key of the month the record is appended in. `'-'`, empty
values and the other fields stay plain. The data key is 32 random bytes, created on a
month's first append and sealed under the sealing root. Destroying a month's key leaves its
notes whole, so the chain still verifies, and its sealed values unreadable; a read then
names the month (`DataKeyDestroyed`).

`loom backup run` destroys a month's key once no restorable backup needs it
(`server/core/governance_journal_keys.py`). A reconcile after a restore replays from the
backup's replay start (its point, or the creation of the oldest mutation in flight while it
was taken) less the write margin, and opens only the records appended after its anchor, the
last record appended an hour before that. A month that ended before the oldest replay start
of every completed backup in `loom.backup_points` younger than
`governance_journal_object_lock_days`, less the margin and the hour, is never opened again
by a restore of one of them. With no such backup no key is destroyed. Only the backups
`loom backup run` recorded count: a restore from a backup taken another way and older than
the oldest recorded one finds the sealed ids of the months already destroyed unreadable. A
person's ids so stay readable in the journal for at most the age of the oldest restorable
backup's replay start, the margin, the hour and the rest of the month their record was
appended in.

## The drainer

`governance_journal_drainer` runs every 5 seconds in the workers process, under the
cluster lease `governance_journal_drain`, so one process appends at a time. A pass:

1. with no genesis yet, waits until every live replica runs the outbox migration, reads
   the head of the other store when one holds a journal (a pass whose read fails appends
   no genesis), then appends it;
2. appends a rotation when the active audit key is new, and a coverage record for each
   governed-field migration every replica now runs;
3. reads the outbox in `(committed_at, record_id)` order from its watermark, the latest
   `committed_at` of any record the journal holds, less a hold-back: the longest a write may
   draw its time before it commits, or the outbox's most delayed replica. It appends each
   row the journal does not hold, in batches of 500, a page at a time: 5,000 rows in
   Postgres, 1,024 (16 objects of 64 notes, one batch of marker writes) on the bucket;
4. counts the rows of the window behind the hold-back and, when the count differs from what
   it saw, reads the window's ids a page at a time and appends the late rows (stragglers);
5. checks the oldest outbox day that ended 8 days ago and lies behind the watermark, 2,000
   record ids a pass, appending any the journal lacks, and drops the day once the journal
   holds each: a whole ClickHouse partition, or one fenced Postgres delete. A page whose
   rows read back short of its absent ids is checked again on the next pass, and the day
   stays.

A pass reads no further page once 20 seconds have gone, and leaves steps 4 and 5 to a later
pass while it is behind. It counts as appended only the records it wrote, never one a
writer racing it wrote first.

The genesis names the active audit key and the keys before it, never one made to sign from
a later time: that key gets its rotation record when it becomes active. The records sign
under the history's current key, and a rotation under the key it replaces too, so the
hourly upkeep that blanks a retired key's private part after its grace
(`audit_keys.ensure`) keeps the key the journal signs under, and keeps every key while the
journal cannot be read. A pass refused for want of a private part reports
`audit_key_gone`, and readiness names the repair.

The watermark comes from the journal, never a local file, so any process can take the
lease over. While the store is down, removals and governance changes are served, their
rows wait in the outbox, and the watermark stays put, so no undrained row leaves. The pass
reports the undrained rows and the oldest one's age: rows past the watermark once the
process has read it from the journal, else rows committed since it first held the lease
without it. A pass that fails under the lease measures the outbox too, so a failure that
repeats every pass still reports the wait. A process reports no reading while another
holds the lease, while the genesis waits for the fleet (a failed pass included), after a
pass that could not take the lease or lost it, after a pass whose outbox read failed,
which that pass's `worker_status` row names as a failed leg, or once its workers lease
goes stale. When the supervisor stops the workers, it drops the drainer's state, so the
process's first pass once they start again takes the lease over and reads the head and
the watermark from the journal.
`LoomGovernanceJournalFailing` fires when that age passes 60 seconds
([alerts](../operations/alerts.md#loomgovernancejournalfailing)).

## Verification

A verification reads the key history from the genesis and rotation records, then each note
in seq order, and stops at the first fault: record 1 is not a genesis (`no_genesis`), a seq
is missing (`gap`), `prev` is not the hash of the note before (`prev_hash`), a note does not
parse or its object's header names no first seq (`malformed`), a note names another record
id (`record_id_mismatch`), a signature fails under the key the history assigns its seq
(`signature`, `unknown_key`, `compromised_key`), or `appended_at` decreases
(`appended_at_decreased`). A genesis or rotation whose body does not state its keys is left
out of the history, so the history check fails. No sealed value is opened.

On the bucket, where the chain ends is never taken from the head object alone. Each object
is written exactly once, so before the notes the verification lists the versions of the
objects from the one holding the record before the range on, one listing page per 1,000, and
fails on a second version or a delete marker (`overwritten`) and on an object number
missing below a listed one (`gap`). It then reads every note through the head object,
whatever seq the head object's header implies, so an object whose notes go back fails
too. A header is only its writer's word, so the object the read starts in must follow the
object before it (`gap`, or `malformed` for a header that names no first seq), and the
drainer refuses to take over at, or chain after, an object that does not. A journal whose
first object does not read is empty only while the listing shows no version of that
object and the genesis marker is absent: a delete marker over it fails (`overwritten`),
and so does a held genesis whose object is gone (`gap`), and the drainer fails each pass
rather than append a second genesis.

`loom reconcile` verifies the journal from the last note appended an hour before its replay
start through the head before any step, and exits 4 when it does not verify, naming the
record and the fault, and for a fault the store shows the object or row that shows it
([replay after a restore](#replay-after-a-restore)). An anchor whose bisection meets a
record that does not read starts from record 1, so the fault is named, never reported as a
read failure. `loom governance-journal export` writes the notes and the audit keys for an
offline check with a standard signed-note verifier.

Readiness lists `governance_journal` as not required: it fails when the store is
unreachable, when the store shows a record written over, removed or out of its chain (its
own read, or a drainer pass that reports `store_fault`), when no drainer pass finished in
the last 60 seconds, when the drainer's last pass could not append to the store
(`store_failed`: a store that answers reads and refuses writes, such as a bucket without
object lock), when an outbox row has waited longer, when the drainer's last pass could not
read the outbox, and when the deployment has no journal store (Loom Lite,
or ClickHouse alone with originals outside S3), which `ops.incidents` then shows as a
standing `warn` incident. The store's failure domain undeclared or shared with ClickHouse
passes readiness and warns. `ops.health` and `loom doctor` show the same, with the repair:
`fail` for an unavailable journal, `warn` for a recovery target not met, no store included.
A failed store read still shows the drainer's last counts, and the genesis when the store
answered.

## Replay after a restore

`loom reconcile` (`server/cli/journal_replay.py`) makes the journal's restrictive records
again in the restored store before the first served read, those this build can carry, and
lists the others for the operator
([the operator's steps](../operations/backup-and-recovery.md#replaying-the-governance-journal)).
A record is selected when it was committed at or after its table group's replay start, the
group's backup point less the write margin; a record that reaches every group (an erasure)
from the earliest. A table that joined a second group (`backup_groups.MOVES`, such as the
namespaces' label settings) takes the earlier of its two groups' starts, since the restore
took it from either path by the layouts they name, which `--point` does not carry
([backup layouts](../operations/backup-and-recovery.md#backup-layouts)). Every restrictive
record after the anchor is opened before anything is applied, so a fault found late cannot
leave a run half done. The outbox rows the journal
lacks are read whether or not the outbox's store was restored, appended, and replayed after
the journal's own records: restored, they are changes the drainer had not appended when
the backup was taken; not, those it had not appended when the workers stopped, and nothing
else makes them again in the restored store. Each record is taken once, from its first row,
as the drainer keeps the first row of an id, also when one batch holds several: a
ClickHouse outbox keeps a row for each attempt at a record whose id every attempt shares
(`stable_record_id`), and an erasure receipt's rows carry different bodies. A record read
from the store the journal followed is taken from there alone. An evidence record
([evidence records](#evidence-records)) changes nothing and is never made again. Governed
writes run before every removal, so holds and revocations are in force first. A genesis
whose coverage start is after the earliest replay start, or no genesis, leaves the
recovery target not met: a change in between is in no record. When the genesis names the
store the journal followed before a change of store, that store is opened read-only and
verified from its own anchor through the record the genesis names, its records are taken
before the journal's own, each record once, and the journal's coverage starts at that
store's genesis.

A governed write's record holds the row's key and each restrictive field's committed value,
not the row's version. `governance_replay` (`server/core/governance_replay.py`) therefore
guards by time: it reads the restored row (under `FINAL`, as a decision read) and writes a
new version, the row with the record's values, only when the row's version was drawn before
the record's commit and the row does not hold those values already. A version is a time in
the column's own unit (nanoseconds to seconds by magnitude, or a `DateTime`), so a restored
row written at or after the commit, which holds a later change such as a reversal, is left
alone. A version kept in whole seconds (a namespace's `updated_at`, a blacklist pattern's
`created_at`) reads as the start of its second, so a change made later in the record's own
second reads as older and the tie goes to the restriction. The new version is the commit
time in that unit, kept above the restored one, so a change made after the restore sorts
above it. Every later entry a run plans for a key, a second page of the same change or a
later record, is planned over the version the run planned for it, so a change paged into
several entries lands as one row. A Postgres head with the ClickHouse table's key and a
version column takes the changed columns as an update guarded by the version, one
transaction a record; a Postgres head keyed apart (a token revocation, a SCIM user, a
machine identity, a principal group) or holding no version column (a service account, an
SSO link, an org admin, an invitation) is written by its own path alone and listed. A value
the record holds by its digest, a row it names by its key alone (a hold placed, a
revocation, an exclusion rule added: only a keep-out entry's record carries its row), a row
it deleted whole and a lowered runtime override the restored store lacks or holds cleared
(no override is the default, wider than the limit) are not carried back either: the run
lists them for the operator and the recovery target is not met.

A removal is made again through the path that made it, for three kinds: `erasure.request`
through the erasure replay, then, without the Postgres authority, the residue census as the
erasure's own census counts it, bounded at the second the erasure was recorded in (under
the authority one store was restored, and a census would count the person's later writes in
the other); `memory.redact` through the redaction replay, except that without the Postgres
authority a version that is the restored live head again (the write that replaced it was
lost) is listed, since a redaction refuses a live head and no other store scrubs it;
`memory.clear` through the bulk tombstone, bounded to rows whose version stamp falls at or
before the clear's recorded time, to the microsecond, and weighing each lock at that time's
second, so a row a lock kept from the clear stays once the lock has lapsed. An erasure runs
again under the requester, times and mirror mark of its `erasure.receipt`; one with no
receipt did not complete, and is left to the recovery worker, which runs its saga again
under the requester and urgency its request record names, but for one the reconcile of a
ClickHouse restore prints for a new request, whose record is skipped. Without the Postgres
authority, a speaker erasure run again finds its decisions again (`discover`): the restore
took back the items its saga recorded, which no other store holds. It finds them from the
preview record its saga erases by, so one whose preview record the restore took back too is
listed for re-issue. The evidence records change nothing and are never selected; the report
counts each kind the run read. Under the Postgres authority after a ClickHouse restore, a
removal whose ClickHouse rows are all projections the reconcile writes again from their
Postgres heads (memory rows with their search documents and vectors: a blacklist sweep) is
carried by that republication. A document's chunks live in ClickHouse alone, so no
document removal is. Every other removal (a memory or version delete, which retires a
procedure's run ledger too, a document deletion or move, which takes its datasets, a held
value's or an opted-out person's purge, a source removal or retirement) retires what was
derived from its rows through its own path, has no replay here, and is listed.

An erasure keeps the documents a legal hold names only through the holds it reads, so a
hold placed after the point that the run cannot make again (its record names the hold by
its key alone) would let an erasure of its org delete them. Every erasure of that org that
completed after the hold, by its receipt or by the erasure ledger under the Postgres
authority, or that has no receipt and may have been running when the hold was placed, is
therefore listed instead of run: the operator places the hold again, then makes those
erasures again. A hold covers documents alone, so a redaction or a clear runs.

Each replay runs inside `governance_journal.replaying(record_id)`: `record` writes no
outbox row and answers that record's id, so a change made again is not journalled a second
time. A `--journal-read-only` drill runs whole inside `governance_journal.drilling()`:
`record` writes no outbox row at all, so no change the drill makes over its restored copies
reaches, through a drainer of its outbox, the journal it reads.

A widening change is never made again: whether it should still hold is a decision for the
people who own it. After the restrictive records the run lists each widening record from
the governance tables' replay start whose change the restored store lacks
(`server/cli/journal_widening.py`), and with `--apply` writes one
`governance.restore_not_reapplied` audit event per row, filed where the change's record
was. It decides from the restored rows read once the outbox is drained, before any step
writes to the restored store, so a version the replay or the source cleanup writes never
reads as holding a lost change. A change is one write: the widening record of a write that
also restricted is its widening part, and another write's restriction of the same row and
field names the change it reverses or supersedes, by the records' `write_id`. A row's
version alone says it holds a change only when the restored copy could hold that version:
drawn before the group's point plus the write margin and before each restrictive record of
the row whose replay may version the row after the change. Any other row is decided by its
values, so a second run of the same restore lists every change the first did, and as
superseded a change the first found held in a row that a later restriction's replay then
wrote. The event names a set's members only where every reader of its scope sees them, and
counts any other set's, a namespace among them; the report names the counted ones for the
operator, unless they are values. The event of a change of a namespace the restore lacks is
filed on its org and says so, naming neither that namespace nor the row, since the org's
admins may not read them. A change the deployment's configuration made (its record carries
`config_generation`) gets no event: the configuration writes it again at the next start, and
the report lists it as re-applied from configuration. An applied run also writes its outcome
as the restored store's row of `loom.deployment_config` (`last_restore:clickhouse` or
`last_restore:postgres`), which the reported readiness check `restore_recovery_target` and
the `loom doctor` line `last_restore` read
([widening changes after a restore](../operations/backup-and-recovery.md#widening-changes-after-a-restore)).

## Erasure

The outbox holds no memory content, and is classified as such in the erasure census
(`NO_MEMORY_CONTENT` and `PG_NO_MEMORY_CONTENT`). An erasure leaves its rows: actor, user
and subject ids, an erasure's scope and a blacklist pattern stay plain in a row until the
row is journalled and sealed, and an org's deletion keeps them: a row stays until its day
ended 8 days ago and the journal holds each of its rows, when the day leaves the outbox. In
the journal those values are sealed under the month's data key, and the journal's tables are
classified with no memory content. The erasure saga's own record goes to the outbox before
the saga's first write, and its receipt before its completed row. `loom reconcile` writes an
erasure's record before it runs the erasure again or requeues it (after a Postgres restore,
once the erasure's refusal rows are copied back), and a redaction it runs again writes a
`memory.redact` record before it scrubs a version, whether the version is below the head or
is the restored copy's head; a drill writes neither.

## Rolling upgrades

The migrations add a table to each store; build N-1 never reads either
([rolling upgrades](rolling-upgrades.md)). A removal served by N-1 writes no record, so a
reader of the outbox counts on full coverage only once every server runs a build that
writes them (`machines.fleet_at` of `OUTBOX_MIGRATION`). N-1's org deletion lists the
ClickHouse tables with an `org` column and does not keep this one, so an org deletion N-1
runs deletes that org's outbox rows, the `org.delete` record N wrote among them. The
drainer appends the genesis only from that fleet check on, when no N-1 runs, so the
journal's coverage starts there: a record lost in the window is one more of the records
N-1 never writes. The journal's Postgres tables are new and N-1 never reads them.

N-1 writes no evidence record: an erasure it completes has no receipt, so a reconcile
after a restore leaves it to the recovery worker, and a pack it exports has no record.
N-1's erasure request record names no requester or urgency, so an erasure it requested
that the recovery worker resumes from the journal names the reconcile as its requester and
runs at normal urgency. A
restore N-1 reconciles leaves no `restore.reconciled` record, so `verify-chain` reports a
window sealed again after it as `journal_rewrite`. N-1's audit verifier writes its
progress row without `journalled_through` and `journalled_record`, so N's next checkpoint
leg walks from the oldest checkpoint again, handing each record under the id it had. N
keeps an erasure's scope whole up to the request's bound where N-1 named a scope over 4 KB
by its digest; either build's reconcile reads both forms.

The drainer seals `requester`, which an erasure's request and receipt and a source rule's
governed-write record carry, by the sealed fields of its own build. The journal store
first ships in the release after 1.4, whose upgrade is a full stop, so no drainer of a
build that leaves `requester` plain appends beside N, and a rollback is the full stop's
restore: no build that would read a sealed requester as text reconciles from the journal.

## Related

- [Storage layout](storage-layout.md)
- [Retention and erasure](../features/memory/retention-and-erasure.md)
- [Configuration](../reference/configuration.md)
