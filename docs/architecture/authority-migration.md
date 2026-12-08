# Moving a deployment's memory authority to Postgres

`loom authority migrate` moves a deployment from the ClickHouse memory authority to
the Postgres memory authority ([storage authority](storage-authority.md)). A deployment
picks its authority at first boot. Without this command, a ClickHouse deployment that
holds memory can never become a Postgres one.

The mover copies with the source's writes stopped. Online pre-copy passes beforehand keep
that window short. There is no online fence, no dual write and no arbiter state machine.
Every state is either "ClickHouse is the authority" or "Postgres is the authority". The
switch is one durable record write after verification, and it is the only step that
cannot be undone.

## Status

| Part                                                                      | In this build                           |
| ------------------------------------------------------------------------- | --------------------------------------- |
| Preconditions, scope fingerprint, `--precopy`, `--status`                 | yes, for the memory heads and revisions |
| The copy of `knowledge_heads`, `knowledge_datasets` and `memory_refusals` | no                                      |
| `--apply` (freeze, fence, delta, switch) and `--abort`                    | no                                      |

A build refuses to boot, and the CLI refuses to run, on a ClickHouse record of an
authority other than the configured one. The refusal names this command. On a
`migrating` record, it says to finish with `--apply` or undo with `--abort`.

## Command

```
loom authority migrate --precopy          # online, repeatable; writes only its pass event to ClickHouse
loom authority migrate --apply            # fences writes, copies the changed scopes, switches
loom authority migrate --status
loom authority migrate --abort            # only while Postgres does not record `postgres`
```

The mover runs under a ClickHouse user of its own and the deployment's `LOOM_PG_DSN`.
`loom instance export` and `import` are not a mover: they rewrite `source_class` and
`actor`, and they admit through `memory.bulk_set`.

## Preconditions

`--precopy` checks these, and `--apply` checks them again:

- **Postgres is empty, or holds this mover's own copy.** Either `loom.authority` is
  absent and `loom.memory_current` is empty, or `loom.authority` records `migrating`
  with this deployment's id. Before writing anything, `--precopy` applies the Postgres
  migrations itself (`pg_migrate.migrate`, under its advisory lock).
- **A second ClickHouse user exists for the Postgres deployment.** It is SQL-managed and
  holds the same `loom.*` privileges. The mover connects as it and checks that
  `CHECK GRANT INSERT ON loom.memory` returns 1. The switch never grants back to the
  fenced user, so the deployment starts on Postgres with the second user's credentials.
- **Loom's ClickHouse user can be fenced.** It is SQL-managed (not defined in XML),
  holds no access-management privilege, holds its `loom.*` privileges directly rather
  than through a role, and is not the mover's user.
- **One Postgres primary holds every head and revision.** The mover estimates the bytes
  from ClickHouse and refuses when the estimate plus 30% headroom exceeds the free space
  the operator gives (`--pg-capacity-gb`). A deployment too large for one primary has no
  path.
- **No TTL and no retention setting on the memory content tables** (`loom.memory`,
  `loom.memory_versions`, the document heads). The mover reads
  `system.tables.create_table_query`, and refuses the retention settings as the Postgres
  authority's boot does.

`--apply` also checks the following after its fence wait. An erasure that runs during a
pre-copy only makes its scopes copy again.

- No unfinished mutation on a copied table.
- No erasure that is queued, in progress or failed. If one is, `--apply` lifts the fence
  and says to start the deployment and let it finish.

## Table classification

Every table the Postgres migrations create has a class, and a unit test
(`tests/unit/test_authority_mover.py`) fails when a table has none.

| Postgres table                        | Class                          | Source                                                                                                                                                                                                                                                        |
| ------------------------------------- | ------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `authority`                           | mover record                   | `migrating` from the first pre-copy, then `postgres` at the switch                                                                                                                                                                                            |
| `scope_generations`                   | derived at the switch          | each namespace's row is its highest seq; each org's `'*'` row and the global `''` row are 0                                                                                                                                                                   |
| `memory_current`                      | copied, scope unit             | `loom.memory FINAL` heads, live and deleted, every column; `seq` points at the head's revision                                                                                                                                                                |
| `memory_revisions`                    | copied, scope unit             | `loom.memory_versions FINAL` in `(version, memory_id)` order, `seq` 1..n per namespace; `committed_at` from the version's time; `audit` `{"migrated": true}`; the payload kept only where `CLEARABLE` excludes the row; the typed metadata columns always set |
| `memory_deliveries`                   | empty by design                | a delivered revision has no row                                                                                                                                                                                                                               |
| `idempotency`                         | copied in the window           | rows unexpired at the read                                                                                                                                                                                                                                    |
| `idempotency_fences`                  | empty by design                |                                                                                                                                                                                                                                                               |
| `erased_memories`, `erased_documents` | empty by design                | they hold ids removed after the switch                                                                                                                                                                                                                        |
| `erasure_ledger`                      | copied in the window, org unit | finished requests unexpired at the read                                                                                                                                                                                                                       |
| `audit_outbox`                        | empty by design                | the audit trail stays in ClickHouse                                                                                                                                                                                                                           |
| `knowledge_heads`                     | copied, scope unit             | the ClickHouse document heads `FINAL`                                                                                                                                                                                                                         |
| `knowledge_deliveries`                | empty by design                |                                                                                                                                                                                                                                                               |
| `knowledge_jobs`                      | drained first                  | `--apply` refuses while one is unfinished                                                                                                                                                                                                                     |
| `knowledge_datasets`                  | copied, org unit               |                                                                                                                                                                                                                                                               |
| `memory_refusals`                     | copied, scope unit             |                                                                                                                                                                                                                                                               |
| cell and tenancy tables               | empty by design                | a migrated deployment is a single deployment                                                                                                                                                                                                                  |
| MCP worker tables                     | empty by design                | the feature is off under the ClickHouse authority                                                                                                                                                                                                             |
| `authority_mover_scopes`              | mover state                    | each scope's fingerprint at its last copy; the switch truncates it                                                                                                                                                                                            |

Vectors, chunks, history projections, audit and analytics stay in ClickHouse.

## The copy unit: a scope, replaced whole

The unit is one `(org, namespace)`. Copying a scope deletes its Postgres rows and inserts
them again from one ClickHouse read, in one Postgres transaction. There is no watermark.
A version is a wall-clock time taken before the embed, so a write that started earlier
can land later, below any watermark. Erasures, redactions and merges change rows without
a new version.

**Change detection** reads ClickHouse only, so neither store reproduces the other's hash.
For each copied table, the mover runs one `GROUP BY org, namespace` over its `FINAL` read,
one partition at a time, computing:

- `count()`;
- `uniqExact` of the sort key;
- `sum(cityHash64(...))` over the identity columns, `version`, `content_sha256` and the
  small columns. It reads no content bytes, and the `sum` makes a duplicate count.

The result is compared only with the fingerprint recorded at that scope's last copy. A
partition whose active part set is unchanged since the last pass is skipped; a merge only
causes a harmless re-check.

**The order.** The fingerprint recorded for a scope is the one computed before its copy
read. A write landing between the two then shows as a change on the next pass.

**Within a copy**, the mover reads the scope's heads before its revisions. A write's
revision lands with its head, through `loom.memory_versions_mv`, so a head read first
finds its revision among those read later. A head that finds none rolls the copy back,
which counts as a failed verification.

**Verification** is the mover's alone. It hashes, with one canonical form, every row it
read from ClickHouse for the copy and every row it reads back from Postgres after the
copy's commit, heads and revisions both; the two must match. It also checks structure:
each head's `seq` exists among the scope's revisions, and the scope has no delivery
row. A scope that fails verification is copied again; three failures in a row stop the
run, naming the scope.

**The answer check before the switch.** `--apply` samples 10,000 random keys, plus 10% of
the scopes copied in its window. It compares `memory.get` and `memory.history` as
Postgres serves them with the ClickHouse authority's answers, using 16 concurrent
readers. A difference stops the run before anything irreversible.

## `--precopy`

`--precopy` runs online and can repeat:

- Its first pass writes `loom.authority` as `migrating` with the deployment id, which
  binds the Postgres to this deployment.
- It runs under a ClickHouse `max_threads` cap (`--threads`, 4 by default) and reports
  rows per second.
- For each scope, it computes the fingerprint. If that differs from the recorded one, it
  copies the scope and verifies it.
- It records each scope's fingerprint per partition, and the active part set it was read
  at, in `loom.authority_mover_scopes`.

Each pass shrinks the set of changed scopes to those written since the last pass.

## `--apply`

1. **Freeze.** Write ClickHouse's record as `migrating` at the next epoch. Both builds of a
   rolling upgrade already refuse to boot, and the CLI refuses to run, on an authority
   other than the configured one, so no new process starts.
2. **Fence.** Revoke `INSERT` and `ALTER` on every copied ClickHouse table from Loom's
   user. The mover's own user keeps them. Then check the effective privilege with Loom's
   own credentials: `CHECK GRANT INSERT ON loom.memory` must return 0, and a probe insert
   into a fenced scratch table must be refused. `loom ch-setup` refuses to run while the
   record says `migrating`, so an install or an upgrade cannot grant back. Then:
   - wait out a write lease;
   - require `system.asynchronous_inserts` to be empty on every replica;
   - sync the replicated copied tables.
3. **Delta.** Check the mutation and erasure preconditions, then run one fingerprint pass
   per table. Copy again and verify every scope that changed since its last
   verification. Copy the window-only tables, then run the answer check.
4. **Switch.** Check the fence again with the old user's credentials. Then, in one Postgres
   transaction, write `loom.authority` as `postgres` at the epoch after the freeze, seed
   `scope_generations`, and truncate the mover's table. After that:
   - write ClickHouse's record as `postgres` at the same epoch;
   - lock the old ClickHouse user (`ALTER USER … HOST NONE`). Loom reaches ClickHouse over
     HTTP, which authenticates every request, so the lock takes effect at once;
   - drop the old user once `--status` shows no query from it since the lock. A process
     the operator missed then fails on every statement instead of writing through the
     ClickHouse authority's path.
5. The operator starts the deployment configured for the Postgres authority, with the
   second ClickHouse user's credentials.

**After a crash**, the operator runs `--apply` again. Steps 1-3 are idempotent. Step 4
reads `loom.authority` first. If that already says `postgres`, it only writes ClickHouse's
record and locks the old user.

**`--abort`** reads `loom.authority` first, and refuses when it says `postgres` or cannot
be read. Otherwise it:

- truncates every copied table, the derived ones and the mover's table;
- deletes `loom.authority`;
- grants back to the old user;
- writes ClickHouse's record as `clickhouse` at a higher epoch.

## The window

The window is the freeze, the fence wait, one fingerprint `GROUP BY` per table, and the
copy of the changed scopes. The fingerprint reads no content bytes and skips partitions
whose part set did not change, so its cost follows the changed partitions, not the
content. The budget is 15 minutes at a billion heads, when at most 1% of scopes changed
since the last pre-copy pass. The runbook has the operator run pre-copy passes until the
changed-scope count predicts a window inside the budget; `--status` prints that
prediction. A full verification of every scope never runs inside the window.

## After the move

A later release deletes the ClickHouse authority's path:

- every `pg.enabled()` branch's ClickHouse side;
- the write leases;
- the ClickHouse write fence;
- the writes to ClickHouse's `idempotency` table;
- the setting value `clickhouse`.

That release refuses to boot on a ClickHouse record, naming this command. On a
`migrating` record, it says to finish with this build's `--apply` or `--abort`.

## Observability and runbook

The runbook's order:

1. backups;
2. the second ClickHouse user, created before `--apply` (`loom ch-setup` refuses once the
   record says `migrating`);
3. pre-copy passes;
4. stop the deployment;
5. `--apply`.

`--status` prints the changed-scope count per table, the last pass's rate and the
predicted window. Each step logs one line and records an `authority_mover` event in
`loom.agent_events`.
