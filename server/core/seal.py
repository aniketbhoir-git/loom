"""Content sealed under a content key: AES-256-GCM over its compressed JSON
(storage-authority.md, "Content keys").

A sealed row keeps its metadata plain and holds the fields it seals as one ciphertext in
`enc`. Every row a writer stores is sealed, and the boot seals the rows an earlier build or
the authority copy stored plain (`server/core/content_keys.py`), so a reader opens one
form. The key is a row of `loom.content_keys`, stored wrapped under its org's wrap key and
unwrapped by the statement that reads it, or for a replay answer the row of `loom.answer_keys`
of its org and of the day of its claim (`server/core/idempotency.py`). Pure: no I/O.
"""

from __future__ import annotations

import base64
import json
import os
import zlib
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Any
from uuid import UUID

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

# A sealed row's ciphertext.
SEALED = "enc"
_NONCE_BYTES = 12
# A content id's key, a row of `loom.content_keys`: its (org, namespace, key_id).
KeyRef = tuple[str, str, UUID]
# How a row of `loom.content_keys` stores its key: encrypted under its org's wrap key of the
# generation it names (`loom.content_key_wraps`), with pgcrypto. AES-256 in CBC mode with no
# padding wraps a random 32-byte key deterministically; the AES-GCM tag of the content
# sealed under it gives integrity.
WRAP_MODE = "aes-cbc/pad:none"


def wrap_key_sql(row: str) -> str:
    """The key of the wrap that the row `row` of `loom.content_keys` names, in a sub-select
    of its own, which Postgres plans apart, run once a key row, as a probe of the wraps'
    primary key (a seq scan while the table fits in a few pages, which costs less). A join
    would let the planner hash the whole wraps table, or probe the key partition by org
    alone, since the org is equal across the three relations."""
    return (
        f"(SELECT ckw.key FROM loom.content_key_wraps ckw "
        f"WHERE ckw.org = {row}.org AND ckw.generation = {row}.wrap)"
    )


def unwrapped_key_sql(where: str) -> str:
    """The plain content key of the row `ck` of `loom.content_keys` that `where` selects,
    unwrapped in SQL under its wrap (`wrap_key_sql`); NULL when it has none, or its wrap is
    gone. No caller names its own rows `ck` or `ckw`, which `where` would then match.

    The key row is read in a sub-select of its own, which `LIMIT 1` keeps Postgres from
    merging into this one, so the unwrap runs once, above the scan of the 64 partitions.
    Merged, it would run in each partition's scan, with 64 copies of the wrap's sub-select
    in the plan every pooled session caches for the statement."""
    return (
        f"(SELECT decrypt(ck.key, {wrap_key_sql('ck')}, '{WRAP_MODE}') FROM "
        f"(SELECT ck.org, ck.wrap, ck.key FROM loom.content_keys ck WHERE {where} LIMIT 1) ck)"
    )


def seal_content(content: Any, key: bytes) -> str:
    """`content`'s JSON, compressed, sealed under `key` with a fresh nonce, in base64.
    Compressed first: Postgres compresses a large plain value, but not ciphertext."""
    nonce = os.urandom(_NONCE_BYTES)
    # Level 1: a document's text can be megabytes, compressed on the event loop.
    plain = zlib.compress(json.dumps(content).encode(), 1)
    return base64.b64encode(nonce + AESGCM(key).encrypt(nonce, plain, None)).decode()


def unseal_content(sealed: str, key: bytes) -> Any:
    """`seal_content`'s content back."""
    blob = base64.b64decode(sealed)
    plain = AESGCM(key).decrypt(blob[:_NONCE_BYTES], blob[_NONCE_BYTES:], None)
    return json.loads(zlib.decompress(plain))


def seal_fields(row: Mapping[str, Any], fields: tuple[str, ...], key: bytes) -> dict[str, Any]:
    """`row` with the `fields` it holds sealed under `key` into `enc`, the rest plain."""
    out = {c: v for c, v in row.items() if c not in fields}
    out[SEALED] = seal_content({f: row[f] for f in fields if f in row}, key)
    return out


def ciphertext(stored: Any, field: str = SEALED) -> str:
    """The ciphertext a stored sealed value holds in `field`. A value stored plain fails,
    whatever its JSON type, or a projection of one that selected a missing `field` as null:
    the boot seals every one before anything serves."""
    sealed = stored.get(field) if isinstance(stored, Mapping) else None
    if not isinstance(sealed, str):
        raise RuntimeError("a row stored plain was read; the boot seal did not run")
    return sealed


def open_fields(row: Mapping[str, Any], key: bytes | None) -> dict[str, Any]:
    """`row` with what `seal_fields` sealed back in place. A row stored plain, or read
    without its key, fails."""
    sealed = ciphertext(row)
    if key is None:
        raise RuntimeError("a sealed row was read without its content key")
    out = {c: v for c, v in row.items() if c != SEALED}
    out.update(unseal_content(sealed, key))
    return out


def rekey(sealed: str, old: bytes, new: bytes) -> str:
    """`seal_content`'s ciphertext `sealed`, opened with `old` and sealed again under `new`
    with a fresh nonce: the compressed content is neither decompressed nor parsed."""
    blob = base64.b64decode(sealed)
    plain = AESGCM(old).decrypt(blob[:_NONCE_BYTES], blob[_NONCE_BYTES:], None)
    nonce = os.urandom(_NONCE_BYTES)
    return base64.b64encode(nonce + AESGCM(new).encrypt(nonce, plain, None)).decode()


@dataclass(frozen=True, kw_only=True)
class SealedTable:
    """A table whose writer stores `column` sealed, a JSON object holding `enc`: the boot
    seals the rows it finds stored plain (`content_keys.seal_plain`)."""

    # The table, in schema `loom`.
    table: str
    # Its primary key's columns, each with its Postgres type.
    key: tuple[tuple[str, str], ...]
    # What a writer seals: a column, or a JSON field of one (`write` stores it back).
    column: str
    # A row's content key, from its key and `extra` columns: a `KeyRef` unless `keys_for`
    # names keys another way.
    key_ref: Callable[[Any], Any]
    # A value stored plain, sealed under its key.
    seal: Callable[[Any, bytes], Any]
    # The columns `key_ref` reads beside the key.
    extra: tuple[str, ...] = ()
    # The SQL test, over `t.<column>`, of a stored value the boot takes as plain (empty: any
    # value that is not a JSON object holding `enc`).
    plain: str = ""
    # How an update stores the sealed value `s.sealed` (empty: `column = s.sealed`).
    write: str = ""
    # The key of each of the refs given, made where missing, in the caller's transaction
    # (None: `loom.content_keys`, through `content_keys.keys_for`).
    keys_for: Callable[[Any, list[Any]], Awaitable[Mapping[Any, bytes]]] | None = None
    # Whether `table` is partitioned by hour (`server.core.hourly_partitions`): the boot
    # also seals each table named as one of its partitions that is not attached. A drop that
    # stops before its `DROP TABLE` leaves one, detached or with its detach pending, which a
    # later drop attaches again when a delivery or a marker points into it
    # (`pg_journal._drop`).
    hourly: bool = False
