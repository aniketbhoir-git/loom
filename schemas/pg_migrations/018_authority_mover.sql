-- The state of `loom authority migrate`'s pre-copy, which copies a ClickHouse
-- deployment's memory into this Postgres before it switches the authority
-- (docs/architecture/authority-migration.md). One row per scope, copied table and
-- ClickHouse partition: the scope's fingerprint in that partition, read before its copy
-- and compared with the next pass's, and the partition's active part set at that read,
-- so a pass skips a partition whose parts did not change. No content: the switch
-- truncates the table.
CREATE TABLE IF NOT EXISTS loom.authority_mover_scopes (
    org text COLLATE "C" NOT NULL,
    namespace text COLLATE "C" NOT NULL,
    source_table text COLLATE "C" NOT NULL,
    partition_id text COLLATE "C" NOT NULL,
    fingerprint text NOT NULL,
    parts text NOT NULL,
    verified_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (org, namespace, source_table, partition_id)
);
-- A pass reads the recorded rows of a partition it recomputes.
CREATE INDEX IF NOT EXISTS authority_mover_scopes_by_partition
    ON loom.authority_mover_scopes (source_table, partition_id);
