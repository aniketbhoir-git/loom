-- A namespace's graph link format, kept beside the graph links it describes
-- (server/memory/store/graph_projections.py), under both memory authorities. The format
-- a namespace is recorded at is decided by a key in the `loom.graph_projections`
-- KeeperMap, which no backup holds, or by its `loom.graph_writes` row in Postgres, which a
-- switch of the authority does not copy. A restore into an empty Keeper and a switch of
-- the authority leave the links and this table together, so a namespace whose links are
-- keyed from its first one is read under the support test again without a relink sweep:
-- a read that finds no format recorded takes it from here and records it again.
--
-- One row per namespace, or one more for each writer that stored it at once, all with
-- the same `format`, written by a quorum insert and read sequentially, so a replica
-- behind the one that stored a row answers with it or refuses the read: 1 for links keyed from the first one, 0 for a namespace that held links
-- before its format was recorded. An org, a namespace and a number: no content, key,
-- agent or user. Rows are never deleted: a namespace an erasure emptied keeps its
-- format, as its KeeperMap key does. Old builds never read or write the table.
CREATE TABLE IF NOT EXISTS loom.graph_link_formats
(
    `org` LowCardinality(String),
    `namespace` LowCardinality(String),
    `format` UInt8,
    `recorded_at` DateTime64(3, 'UTC') DEFAULT now64(3)
)
ENGINE = ReplacingMergeTree(recorded_at)
ORDER BY (org, namespace)
SETTINGS index_granularity = 1024, non_replicated_deduplication_window = 1000;
