-- The format of a namespace's row links since its first one, claimed once before that
-- link is written (server/memory/store/graph_projections.py): a graph read tests a
-- namespace recorded at the current format against the rows behind its facts before a
-- relink sweep has gone past it. NULL: nothing recorded. Builds before this one never
-- read it.
ALTER TABLE loom.graph_writes ADD COLUMN IF NOT EXISTS link_format smallint;
