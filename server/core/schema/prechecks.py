"""Checks the migration runner makes before a file, dry runs included: each refuses the
run, naming what stands in its way, where the file alone could not say why it must not
run. A check names an org and a namespace through `quoted_scope`. Then the fills
(`FILLS`): each writes what its file needs in place before the file runs, and in a dry
run reports what it would write. Both are keyed by the file's name without its number, so
a renumbered file keeps them."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Coroutine, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any, cast

from server.core.ch import decision_settings
from server.core.ch_names import SCHEMA, physical
from server.core.listed_names import quoted_scope
from server.core.naming import (
    MIRROR_REFUSED,
    SHADOW_REFUSED,
    STORE_REFUSED,
    mirror_name_sql,
    shadow_name_sql,
    store_name_sql,
)
from server.core.schema.vector_codec_ddl import codec_width
from server.core.vectors.index.domain import COPY_NAMESPACES, READY

if TYPE_CHECKING:
    from clickhouse_connect.driver.client import Client
    from clickhouse_connect.driver.summary import QuerySummary

# Each table where a namespace is registered or holds content: the condition under which
# its row is live, and whether it is read FINAL (a ReplacingMergeTree). A ledger row only
# names a namespace, and a chunk belongs to a document read here. The namespace census
# also counts state a new owner of a name would inherit (grants, hooks, open erasures);
# this asks only whether the name is in use.
_LIVE_ROWS = {
    "namespaces": ("active", True),
    "code_repos": ("active", True),
    "knowledge_sources": ("active", True),
    "memory": ("tombstoned_at IS NULL", True),
    "documents": ("superseded_at IS NULL", True),
    "conversation_threads": ("tombstoned_at IS NULL", True),
    "conversations": ("tombstoned_at IS NULL", False),
}
# With the build before this one, what the operator does with each namespace of a reserved
# form before migrating again.
_REMOVE = (
    "erase what each holds (erasure.request), remove its code repository (code.repo.remove) "
    "and delete it (namespace.delete)"
)


def no_mirror_names(ch: Client) -> None:
    """Once the gate reserves `acl-<24 hex>` for mirrors, a namespace already of that form
    would be cut off from every token: refuse while one is registered or holds live rows
    in ClickHouse."""
    _refuse_while_held(ch, mirror_name_sql(), MIRROR_REFUSED)


def no_store_names(ch: Client) -> None:
    """Once the gate reserves `crs-<24 hex>` for code stores, a namespace already of that
    form would be cut off from every token: refuse while one is registered or holds live
    rows in ClickHouse."""
    _refuse_while_held(ch, store_name_sql(), STORE_REFUSED)


def no_shadow_names(ch: Client) -> None:
    """Once the gate reserves `<namespace>~derived` for derived rows, a namespace already of
    that form would be cut off from every token, and an erasure of the name before
    `~derived` would reach it: refuse while one is registered or holds live rows in
    ClickHouse. Such a name is an ordinary namespace's, so what it holds is moved first."""
    moved = f"move what each holds to a namespace of another name, then {_REMOVE}"
    _refuse_while_held(ch, shadow_name_sql(), SHADOW_REFUSED, moved)


def _present(ch: Client, tables: list[str]) -> list[str]:
    """Which of `tables` exist: a dry run against a new server has not made them yet,
    and there is nothing to find in a table that does not exist."""
    rows = ch.query(
        "SELECT name FROM system.tables "
        "WHERE database = {db:String} AND name IN {names:Array(String)}",
        parameters={"db": physical(SCHEMA), "names": tables},
    ).result_rows
    return [name for (name,) in rows]


def _refuse_while_held(ch: Client, name_term: str, refused: str, remedy: str = _REMOVE) -> None:
    """Refuse the run while a namespace whose name `name_term` matches is registered or
    holds live rows, saying to do `remedy` with the build before this one. A scan of the
    namespace column finds the names; only their rows are read whole, by key, to tell
    whether any is live. The refusal names each such namespace as one quoted name of its
    org and namespace (`quoted_scope`)."""
    # Each live namespace of the form, under the name the refusal writes for it, with
    # the tables it holds rows in.
    found: dict[str, list[str]] = {}
    for table in _present(ch, list(_LIVE_ROWS)):
        live, final = _LIVE_ROWS[table]
        # The client names the configured database for each `loom.` table.
        read = f"loom.{table}" + (" FINAL" if final else "")
        rows = ch.query(
            f"SELECT DISTINCT org, namespace FROM {read} WHERE (org, namespace) IN "
            f"(SELECT org, namespace FROM loom.{table} WHERE {name_term}) "
            f"AND {live}"
        ).result_rows
        for org, namespace in rows:
            # Two names that cannot be listed are written alike: a table is named once.
            tables = found.setdefault(quoted_scope(org, namespace), [])
            if table not in tables:
                tables.append(table)
    if found:
        raise RuntimeError(
            f"{refused}, and these exist: {_listed(found)}. With the build before this one, "
            f"{remedy}, then migrate again"
        )


# The live heads that hold an access list outside a mirror, counted per namespace. The
# inner scan reads two key columns and `access_json` without FINAL; only the namespaces
# it finds are read whole, by key, to tell whether such a head is live.
_ORDINARY_ACCESS = (
    "SELECT org, namespace, count() FROM loom.documents FINAL "
    "WHERE (org, namespace) IN (SELECT org, namespace FROM loom.documents "
    f"WHERE access_json != '' AND NOT {mirror_name_sql()}) "
    "AND superseded_at IS NULL AND access_json != '' GROUP BY org, namespace"
)


def no_ordinary_access_lists(ch: Client) -> None:
    """Once the store refuses an access list outside a mirror, a live head that holds one
    in an ordinary namespace is read by every reader of it and can never be written
    again: refuse while one exists in ClickHouse, naming its namespace and count."""
    if not _present(ch, ["documents"]):
        return
    found: dict[str, list[str]] = {}
    for org, namespace, count in ch.query(_ORDINARY_ACCESS).result_rows:
        # Two names that cannot be listed are written alike: their counts stand together.
        found.setdefault(quoted_scope(org, namespace), []).append(str(count))
    if found:
        raise RuntimeError(
            f"documents with an access list live outside a mirror: {_listed(found)}. With "
            "the build before this one, delete them (knowledge.delete) or remove their "
            "source with its documents (knowledge.source.remove with delete_documents), "
            "then migrate again"
        )


def _listed(found: dict[str, list[str]]) -> str:
    """The first ten namespaces with what each holds (its tables, or a count), and how
    many more there are."""
    names = sorted(found)
    shown = ", ".join(f"{name} ({', '.join(found[name])})" for name in names[:10])
    return shown if len(names) <= 10 else f"{shown} and {len(names) - 10} more"


# The `corpus` of loom.session_term_freq's progress markers: (org, namespace, BACKFILLED)
# once `loom lexical-stats-rebuild` filled a namespace, ('', '', BACKFILLED) once
# `--backfill` filled every one. No statistics read names it.
BACKFILLED = "backfilled"
# The most rows the session_term_backfill migration takes on at boot, in both tables
# together: below what it aggregated in 120 s, half its statements' max_execution_time,
# on a busy two-CPU, 3 GiB server with turns of about 900 characters, one word in ten
# unique to its turn (1.5 million).
SESSION_BACKFILL_MAX_ROWS = 1_000_000  # not a setting: a measured bound
# Minutes `loom lexical-stats-rebuild --backfill` takes per 100M turns: that server took
# 150, and a turn with more unique words (paths, hashes, ids) takes longer.
SESSION_BACKFILL_MIN_PER_100M = 180  # not a setting: a measured rate


def session_backfill_fits(ch: Client) -> None:
    """Refuse the session_term_backfill migration where its two statements, which cannot
    resume, could outlast their max_execution_time: more rows in loom.conversations and
    loom.memory_evidence than SESSION_BACKFILL_MAX_ROWS, and no marker from
    `loom lexical-stats-rebuild --backfill`. Part metadata counts every row, deleted and
    tool turns included, so the check errs toward refusing."""
    if _present(ch, ["session_term_freq"]):
        marked = ch.query(
            "SELECT count() FROM loom.session_term_freq "
            "WHERE org = '' AND namespace = '' AND corpus = {c:String}",
            parameters={"c": BACKFILLED},
        ).result_rows[0][0]
        if marked:
            return
    rows = ch.query(
        "SELECT sum(rows) FROM system.parts WHERE active AND database = {db:String} "
        "AND table IN ('conversations', 'memory_evidence')",
        parameters={"db": physical(SCHEMA)},
    ).result_rows[0][0]
    if int(rows or 0) > SESSION_BACKFILL_MAX_ROWS:
        raise RuntimeError(
            f"session word statistics: {int(rows):,} turns are too many to backfill at boot. "
            "The previous build keeps serving. With this build's CLI against this database, "
            "run loom lexical-stats-rebuild --backfill (resumable; about "
            f"{SESSION_BACKFILL_MIN_PER_100M} min per 100M turns), then migrate again."
        )


# The document index's state table, whose `copy/documents` rows say which coded copies
# are complete (`methods.COPY_SLOT`); under the Postgres authority its rows are
# Postgres's.
_STATE_TABLE = "loom.chunk_vector_state"
_COPY_SLOT = "copy/documents"
# The models the chunk vectors are of, a retired ingestion's too: `COPY_NAMESPACES` lists
# the namespaces whose live chunks hold one.
_CHUNK_MODELS = "SELECT DISTINCT embedding_model FROM loom.chunks WHERE embedding_dim > 0"
# The codec of the copy's vector column, which a coded install declares with its width.
_COPY_CODEC = (
    "SELECT compression_codec FROM system.columns WHERE database = {db:String} "
    "AND table = 'chunk_ivf' AND name = 'embedding'"
)
# The chunk vectors of these models, by namespace, model and width, whose width is not the
# coded copy's, which refuses them: an earlier model's, kept with a retired ingestion, that
# no search of the serving model reads. The fill counts those of the namespaces it copies.
_OTHER_WIDTHS = (
    "SELECT org, namespace, embedding_model, embedding_dim, count() FROM loom.chunks "
    "WHERE embedding_model IN {models:Array(String)} AND embedding_dim NOT IN (0, {width:UInt16}) "
    f"AND doc_superseded_at IS NULL AND NOT {shadow_name_sql()} "
    "GROUP BY org, namespace, embedding_model, embedding_dim"
)
# The chunk rows one statement of the copy fill takes, and the other versions of its last
# chunk: few enough that a statement ends well inside the runner's read timeout (at least
# 300 s) and holds a few hundred MiB, since the insert buffers its rows' vectors, however
# long or often revised the documents, and enough that the walk sends few statements.
# not a setting: a bound on one statement's time and memory, not on the copy
FILL_ROWS = 20_000
# The copied vectors between two lines of the fill's progress.
# not a setting: how often a long first boot says it is still copying
FILL_REPORT_EVERY = 1_000_000
_FILL_NS = "org = {org:String} AND namespace = {ns:String} AND embedding_model = {model:String}"
# The chunk rows whose vector the copy can hold: of the width its codec declares, or of
# any with `{width:UInt16}` 0, for a plain copy.
_FILL_WIDTH = "embedding_dim > 0 AND ({width:UInt16} = 0 OR embedding_dim = {width:UInt16})"
# The chunks past the walk's last one, `({after:String}, {after_idx:Int64})`, and through
# the statement's last, `({upto:String}, {upto_idx:Int64})`, along the key's
# `(source_uri, chunk_idx)`: a statement takes every version of each chunk it reaches, so
# no copy key spans two statements. The walk starts after `('', -1)`.
_FILL_AFTER = (
    "(source_uri > {after:String} "
    "OR (source_uri = {after:String} AND chunk_idx > {after_idx:Int64}))"
)
_FILL_RANGE = (
    f"{_FILL_AFTER} AND (source_uri < {{upto:String}} "
    "OR (source_uri = {upto:String} AND chunk_idx <= {upto_idx:Int64}))"
)
# The address and chunk of the last of the next `{n:UInt32}` chunk rows of the walk that no
# erasure stamped (`doc_superseded_at`) and that carry a vector the copy can hold, and how
# many there are: none past the last one. It reads along the chunks' key.
FILL_UPTO = (
    "SELECT max(source_uri), argMax(chunk_idx, (source_uri, chunk_idx)), count() "
    "FROM (SELECT source_uri, chunk_idx FROM loom.chunks "
    f"WHERE {_FILL_NS} AND {_FILL_AFTER} AND {_FILL_WIDTH} AND doc_superseded_at IS NULL "
    "ORDER BY source_uri, chunk_idx LIMIT {n:UInt32})"
)
# The copy rows the chunk rows of one range of the walk lack, copied inside ClickHouse as
# a chunk write takes them (`vector_copy.copy_rows`): one a key, of each chunk row no
# erasure stamped that carries a vector the copy can hold and has no copy row at its key,
# a retired version's too, which a restore serves again with no copy row of its own
# (`chunk_writes`), with the chunk's own retention stamps, in the fresh tier (`set_id`,
# `cid` and `band` 0), which every read probes and the `ivf` turns place. A statement run
# twice copies nothing more. The target's columns are spelled out, those of the copy at
# migration 441 that the fill writes (`part_key` takes its default), which the fill
# precedes: a column a later migration adds keeps its default here, and that migration
# fills it (tests/unit/test_copy_fill_before_migration.py).
FILL_COPY = (
    "INSERT INTO loom.chunk_ivf (org, namespace, embedding_model, set_id, cid, band, "
    "source_uri, chunk_idx, doc_version, hidden, agent, user_id, session_id, label_set_id, "
    "reach_removed, embed_input_sha256, embedding, created_at, retention_days, "
    "org_retention_days, warm_days) "
    "SELECT org, namespace, embedding_model, 0, 0, 0, source_uri, chunk_idx, doc_version, "
    "hidden, agent, user_id, session_id, label_set_id, reach_removed, embed_input_sha256, "
    "embedding, created_at, retention_days, org_retention_days, warm_days "
    f"FROM loom.chunks WHERE {_FILL_NS} AND {_FILL_RANGE} AND {_FILL_WIDTH} "
    "AND length(embedding) = embedding_dim AND doc_superseded_at IS NULL "
    "AND (source_uri, chunk_idx, doc_version) NOT IN (SELECT source_uri, chunk_idx, "
    f"doc_version FROM loom.chunk_ivf WHERE {_FILL_NS} AND {_FILL_RANGE}) "
    "LIMIT 1 BY source_uri, chunk_idx, doc_version"
)


def _on_own_loop[T](work: Callable[[], Coroutine[Any, Any, T]]) -> T:
    """Run an async read from this synchronous runner. Boot calls the runner on its event
    loop's thread, where no second loop can run, so the read runs on a short-lived thread
    with a loop of its own."""
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, work()).result()


async def _ready_in_postgres() -> list[Any]:
    """The `copy/documents` rows of the document state that say `ready`, read on a
    connection of its own: a pool opened on the runner's short-lived loop would outlive
    it."""
    from server.core import pg
    from server.core.vectors.index import pg_state

    async with pg.dedicated() as conn:
        return list(await conn.fetch(pg_state.MODELS_HOLDING, _COPY_SLOT, READY))


def _ready_copies(ch: Client) -> set[tuple[str, str, str]]:
    """The (org, namespace, model) of every coded copy whose `copy/documents` row says
    `ready`, read where the document state lives: Postgres under the Postgres authority,
    else ClickHouse."""
    from server.core import pg
    from server.core.vectors.index.state import models_holding_sql

    rows: Sequence[Sequence[Any]]
    if pg.enabled():
        rows = [(r["org"], r["namespace"], r["model"]) for r in _on_own_loop(_ready_in_postgres)]
    else:
        rows = ch.query(
            models_holding_sql(_STATE_TABLE),
            parameters={"slot": _COPY_SLOT, "value": READY},
            settings=_fill_settings(),
        ).result_rows
    return {(str(o), str(n), str(m or "")) for o, n, m in rows}


def copy_backfill_complete(ch: Client, dry: bool, new_width: int | None) -> None:
    """Complete the coded copies before the migration from which a document chunk stores no
    vector of its own in loom.chunks, its copy row being the one place a search reads it.
    A namespace that holds chunk vectors no erasure stamped of a model the copies are for
    (`COPY_NAMESPACES`) and has no `ready` copy of that model has the copy rows its chunks
    lack copied here, inside ClickHouse, about `FILL_ROWS` chunk rows a statement
    (`FILL_COPY`), with a line of progress at each `FILL_REPORT_EVERY` rows. A dry run
    reports how many namespaces it copies and how many chunk vectors they hold, against a
    store from before the copy too, where the copy is to be coded at `new_width` (None:
    plain), the width the run creates a vector table at.

    The copies are for the models their `ready` rows name: the back-fill of a build that
    had one writes them for the model that serves, and an embedding rebuild's publication
    clears every one, so they name the model the chunks were last embedded with. With no
    `ready` copy at all, as on an upgrade from 1.4, whose builds keep no copy, every model
    the chunks hold is copied. An access mirror keeps its chunks' vectors but is copied
    all the same: from this migration on, every read and copy of a namespace's vectors but
    a derived shadow's reads its copy. A shadow has no copy and is not listed. A coded
    copy holds vectors of its codec's width alone: a chunk vector of another width, an
    earlier model's, is left out and counted (`_OTHER_WIDTHS`).

    No chunk is written without its copy row while the fill runs: the first release after
    1.4 is a full stop (docs/operations/upgrades.md), and every later build writes a
    chunk's copy row with the chunk. The daily count writes each namespace's `ready` row
    on the first pass of the index worker (`vector_copy_state`)."""
    present = _present(ch, ["chunks", "chunk_ivf"])
    if "chunks" not in present:
        return  # a dry run against a new server
    # A dry run against a store from before the copy, as from 1.4, finds no copy `ready`;
    # a run has made the copy and its state table by this file.
    copied = "chunk_ivf" in present
    reads = _fill_settings()
    ready = _ready_copies(ch) if copied else set()
    if ready:
        models = {m for _, _, m in ready}
    else:
        models = {str(m) for (m,) in ch.query(_CHUNK_MODELS, settings=reads).result_rows}
    todo: list[tuple[str, str, str, int]] = []
    for model in sorted(models):
        rows = ch.query(COPY_NAMESPACES, parameters={"model": model}, settings=reads)
        todo += [
            (o, ns, model, int(n)) for o, ns, n in rows.result_rows if (o, ns, model) not in ready
        ]
    if not todo:
        return
    width = (_copy_width(ch) if copied else new_width) or 0
    if width:
        _say_other_widths(ch, todo, width)
    vectors = sum(n for *_, n in todo)
    if dry:
        print(
            f"    · the run copies the copy rows {len(todo):,} namespaces lack, of their "
            f"{vectors:,} chunk vectors, into loom.chunk_ivf"
        )
        return
    print(
        f"    · copying the copy rows {len(todo):,} namespaces lack, of their {vectors:,} "
        "chunk vectors, into loom.chunk_ivf"
    )
    done = 0
    for org, namespace, model, _ in todo:
        scope: dict[str, Any] = {"org": org, "ns": namespace, "model": model, "width": width}
        done = _fill_copy(ch, scope, done)
    print(f"    · copied {done:,} copy rows into loom.chunk_ivf")


def _say_other_widths(ch: Client, todo: list[tuple[str, str, str, int]], width: int) -> None:
    """Say how many chunk vectors of the namespaces the fill copies, of each model and
    width, the coded copy cannot hold."""
    scopes = {(o, ns, m) for o, ns, m, _ in todo}
    params = {"models": sorted({m for _, _, m in scopes}), "width": width}
    left: dict[tuple[str, int], int] = {}
    for o, ns, model, dim, n in ch.query(
        _OTHER_WIDTHS, parameters=params, settings=_fill_settings()
    ).result_rows:
        if (o, ns, model) in scopes:
            left[(str(model), int(dim))] = left.get((str(model), int(dim)), 0) + int(n)
    for (model, dim), n in sorted(left.items()):
        print(
            f"    · leaves out {n:,} chunk vectors of {model}, {dim:,} wide: "
            f"the copy's are {width:,} wide"
        )


def _fill_settings() -> dict[str, int]:
    """The settings of the fill's reads: the decision settings, since a namespace or a row a
    read missed would lose its vectors to the clear pass, and sequential consistency, as
    the runner sends on a data migration's reads of loom tables
    (`migrate._consistency_settings`), with which a SharedMergeTree replica reads the parts
    the others wrote."""
    return {**decision_settings(), "select_sequential_consistency": 1}


def _copy_width(ch: Client) -> int | None:
    """The width the copy's vector column is coded at, None for a plain one."""
    rows = ch.query(_COPY_CODEC, parameters={"db": physical(SCHEMA)}).result_rows
    return codec_width(str(rows[0][0])) if rows else None


def _fill_copy(ch: Client, scope: dict[str, Any], done: int) -> int:
    """Copy the copy rows one namespace's chunks of one model lack, along their key;
    `done` plus the rows copied, with a line at each `FILL_REPORT_EVERY` passed."""
    settings = _fill_settings()
    after: tuple[str, int] = ("", -1)
    while True:
        params = {**scope, "after": after[0], "after_idx": after[1], "n": FILL_ROWS}
        [(upto, upto_idx, rows)] = ch.query(
            FILL_UPTO, parameters=params, settings=settings
        ).result_rows
        if not int(rows):
            return done
        bound = {**params, "upto": str(upto), "upto_idx": int(upto_idx)}
        # A statement that returns no rows answers its summary.
        summary = cast("QuerySummary", ch.command(FILL_COPY, parameters=bound, settings=settings))
        copied = done + int(summary.written_rows)
        if copied // FILL_REPORT_EVERY > done // FILL_REPORT_EVERY:
            print(f"    · copied {copied:,} copy rows so far")
        if int(rows) < FILL_ROWS:
            return copied  # the last of the walk's chunks
        done, after = copied, (str(upto), int(upto_idx))


PRECHECKS: dict[str, Callable[[Client], None]] = {
    "mirror_names_reserved.sql": no_mirror_names,
    "access_lists_in_mirrors.sql": no_ordinary_access_lists,
    "store_names_reserved.sql": no_store_names,
    "session_term_backfill.sql": session_backfill_fits,
    "label_state.sql": no_shadow_names,
}

# The fills, each called with whether the run is a dry run and the width the run codes a
# new vector table at (None: plain).
FILLS: dict[str, Callable[[Client, bool, int | None], None]] = {
    "chunk_vectors_in_copy.sql": copy_backfill_complete,
}
