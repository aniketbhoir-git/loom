"""memory.amend end to end against the running control plane: the correction of a
bounded past span and the head's copy above it, what reads at another time answer
afterwards, the refusals, and the two rows under concurrent writers.

The history mirror is `loom.memory_versions`. Record times are taken from the stamps
the writes answer with, so no test waits for a clock to pass.
"""

from __future__ import annotations

import asyncio
import json
import random
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from server.core.past_time import bound_time, record_bound_ns
from server.memory.domain.past_time import decide
from server.memory.store.past_time import VERSIONS_PER_KEY
from tests.integration._eventually import eventually
from tests.integration._resources import minted_identity, past_rate_limit

AGENT = "writer"
A, B, C = "the on-call owner is A", "the on-call owner was B", "the on-call owner was C"


def _now() -> datetime:
    return datetime.now(UTC).replace(microsecond=0)


# One instant for the whole run: a span named twice is the same span.
_T = _now()


def _ago(days: float) -> datetime:
    return _T - timedelta(days=days)


def _before(version: int) -> datetime:
    """The last record time that does not hold `version`: the microsecond before its own."""
    return bound_time(version) - timedelta(microseconds=1)


def _wire(fields: dict[str, Any]) -> dict[str, Any]:
    return {k: v.isoformat() if isinstance(v, datetime) else v for k, v in fields.items()}


@pytest.fixture
def me(mint_test_token: Any) -> dict[str, str]:
    return minted_identity(mint_test_token, "amend")


@pytest.fixture
async def client(control_plane_url: str, me: dict[str, str]) -> AsyncIterator[httpx.AsyncClient]:
    async with httpx.AsyncClient(
        base_url=control_plane_url,
        headers={"Authorization": f"Bearer {me['token']}"},
        timeout=120,
    ) as c:
        yield c


@pytest.fixture
async def admin(
    control_plane_url: str, me: dict[str, str], mint_test_token: Any
) -> AsyncIterator[httpx.AsyncClient]:
    token = mint_test_token(org=me["org"], namespaces=["*"], roles=["org_admin", "admin", "writer"])
    async with httpx.AsyncClient(
        base_url=control_plane_url, headers={"Authorization": f"Bearer {token}"}, timeout=120
    ) as c:
        yield c


async def _post(
    client: httpx.AsyncClient, me: dict[str, str], op: str, **body: Any
) -> httpx.Response:
    sent = {"org": me["org"], "namespace": me["namespace"], **_wire(body)}
    return await past_rate_limit(lambda: client.post(f"/v1/{op}", json=sent))


async def _ok(
    client: httpx.AsyncClient, me: dict[str, str], op: str, **body: Any
) -> dict[str, Any]:
    r = await _post(client, me, op, **body)
    assert r.status_code == 200, f"{op}: {r.status_code} {r.text[:400]}"
    return dict(r.json())


async def _set(
    client: httpx.AsyncClient, me: dict[str, str], key: str, value: str = A, **fields: Any
) -> dict[str, Any]:
    body = {"agent": AGENT, "memory_key": key, "memory_type": "semantic", "value": value}
    return await _ok(client, me, "memory.set", **{**body, **fields})


async def _amend(
    client: httpx.AsyncClient,
    me: dict[str, str],
    key: str,
    value: str,
    start: float,
    end: float,
    **fields: Any,
) -> dict[str, Any]:
    """Amend `[start, end)` of `key`, both in days before now."""
    span = {"valid_from": _ago(start), "valid_to": _ago(end)}
    out = await _ok(client, me, "memory.amend", memory_key=key, value=value, **span, **fields)
    assert out["amended"], out
    return out


async def _get(
    client: httpx.AsyncClient, me: dict[str, str], key: str, **fields: Any
) -> dict[str, Any]:
    return await _ok(client, me, "memory.get", **{"agent": AGENT, "memory_key": key, **fields})


async def _held(
    client: httpx.AsyncClient, me: dict[str, str], key: str, about: float, **fields: Any
) -> Any:
    """What `key` answers about the day `about` days before now: its text, or its verdict
    when it answers none."""
    out = await _get(client, me, key, as_of=_ago(about), **fields)
    return out["value"] if out["verdict"] == "value" else out["verdict"]


def _mirror(ch: Any, me: dict[str, str], key: str) -> list[dict[str, Any]]:
    """The versions of `key` the history mirror holds, oldest first, one a version."""
    r = ch.query(
        "SELECT version, value, source_trace, valid_at, valid_to, actor, source_class,"
        " tombstoned_at, toString(content_sha256) AS content_sha256 FROM loom.memory_versions"
        " WHERE org = {org:String} AND namespace = {ns:String} AND memory_key = {key:String}"
        " ORDER BY version LIMIT 1 BY version",
        parameters={"org": me["org"], "ns": me["namespace"], "key": key},
    )
    rows = [dict(zip(r.column_names, row, strict=True)) for row in r.result_rows]
    for row in rows:
        row["value"] = json.loads(row["value"]) if row["value"] else row["value"]
    return rows


async def _mirrored(ch: Any, me: dict[str, str], key: str, versions: int) -> list[dict[str, Any]]:
    """The mirror's rows of `key` once it holds `versions` of them."""

    async def rows() -> list[dict[str, Any]] | None:
        got = await asyncio.to_thread(_mirror, ch, me, key)
        return got if len(got) >= versions else None

    return await eventually(rows, description=f"{versions} versions of {key} in the mirror")


def _document(ch: Any, me: dict[str, str], key: str) -> list[tuple[Any, ...]]:
    """The live search document rows of `key`."""
    r = ch.query(
        "SELECT version, valid_at, valid_to, content_sha256, status, expires_at"
        " FROM loom.memory_embeddings FINAL"
        " WHERE org = {org:String} AND namespace = {ns:String} AND memory_key = {key:String}"
        " AND tombstoned_at IS NULL ORDER BY version",
        parameters={"org": me["org"], "ns": me["namespace"], "key": key},
    )
    return [tuple(row) for row in r.result_rows]


def _naive(at: datetime) -> datetime:
    return at.astimezone(UTC).replace(tzinfo=None)


async def test_both_rows_reach_the_mirror_under_both_authorities(client, me, ch_client) -> None:
    """Fails when the mirror lacks the correction or the head's copy, or their stamps
    are not two apart with the head's copy above."""
    first = await _set(client, me, "oncall", valid_at=_ago(30))
    out = await _amend(client, me, "oncall", B, 20, 10)
    assert out["head_version"] == out["correction_version"] + 2 > first["version"]
    rows = await _mirrored(ch_client, me, "oncall", 3)
    assert [r["version"] for r in rows] == [
        first["version"],
        out["correction_version"],
        out["head_version"],
    ]
    correction, copy = rows[1], rows[2]
    assert (correction["value"], copy["value"]) == (B, A)
    assert correction["source_trace"] == "amend:" and copy["source_trace"] == ""
    assert (correction["valid_at"], correction["valid_to"]) == (_naive(_ago(20)), _naive(_ago(10)))
    assert datetime.fromisoformat(out["head_valid_from"]) == _ago(10)
    assert correction["content_sha256"] == out["content_sha256"] != copy["content_sha256"]
    assert (out["memory_id"], out["memory_key"]) == (first["memory_id"], "oncall")


async def test_oracle_through_public_ops(client, me) -> None:
    """The five answers of a key set as valid from day 30, with days 20 to 10 amended."""
    hour_ago = _now() - timedelta(hours=1)
    await _set(client, me, "oncall", valid_at=_ago(30))
    out = await _amend(client, me, "oncall", B, 20, 10)
    before_amend = _before(out["correction_version"])
    assert await _held(client, me, "oncall", 15, known_as_of=hour_ago) == "no_recorded_assertion"
    assert await _held(client, me, "oncall", 15, known_as_of=before_amend) == A
    assert await _held(client, me, "oncall", 15) == B
    assert await _held(client, me, "oncall", 25) == A
    assert await _held(client, me, "oncall", 5) == A


async def test_head_unchanged_at_present_time(client, me, ch_client) -> None:
    """Fails when an amend of a span before the head's start changes what memory.get,
    memory.search or the search document hold, apart from the head's version."""
    await _set(client, me, "oncall", valid_at=_ago(5))
    moving = {"version", "version_text"}

    async def now_held() -> tuple[dict[str, Any], list[Any], list[tuple[Any, ...]]]:
        got = await _get(client, me, "oncall")
        found = await _ok(client, me, "memory.search", agent=AGENT, query="on-call owner")
        hits = [(h["memory_key"], h.get("content_excerpt")) for h in found["results"]]
        return (
            {k: v for k, v in got.items() if k not in moving},
            hits,
            await asyncio.to_thread(_document, ch_client, me, "oncall"),
        )

    # Under Postgres memory.set answers at its commit, before the lanes publish its search
    # document, and an amend past its lease before its rows: compare once both are in.
    await eventually(
        lambda: asyncio.to_thread(_document, ch_client, me, "oncall"),
        description="the head's search document",
    )
    before = await now_held()
    assert before[1] and before[2], "the head is not searchable: nothing was compared"
    out = await _amend(client, me, "oncall", B, 20, 10)
    assert datetime.fromisoformat(out["head_valid_from"]) == _ago(5)
    await _mirrored(ch_client, me, "oncall", 3)
    assert await now_held() == before
    assert (await _get(client, me, "oncall"))["version"] == out["head_version"]


async def test_span_overlapping_head_moves_its_start(client, me, ch_client) -> None:
    """Fails when the head's stated start, on the memory row or on its search document,
    is not the end of a span that overlaps it, or its text changed."""
    await _set(client, me, "oncall", valid_at=_ago(30))
    out = await _amend(client, me, "oncall", B, 20, 10)
    end = datetime.fromisoformat(out["head_valid_from"])
    assert end == _ago(10)
    head = await _get(client, me, "oncall")
    assert (head["value"], head["version"]) == (A, out["head_version"])
    assert datetime.fromisoformat(head["valid_at"]).replace(tzinfo=UTC) == end

    async def document_moved() -> bool:
        rows = await asyncio.to_thread(_document, ch_client, me, "oncall")
        return bool(rows) and all(r[1] == _naive(end) for r in rows)

    await eventually(document_moved, description="the search document to state the new start")
    found = await _ok(client, me, "memory.search", agent=AGENT, query="on-call owner")
    assert [h["memory_key"] for h in found["results"]] == ["oncall"]


async def test_span_before_head_leaves_it(client, me) -> None:
    """Fails when a span that ends at or before the head's world start moves that start."""
    await _set(client, me, "oncall")
    out = await _amend(client, me, "oncall", B, 20, 10)
    assert out["head_valid_from"] is None
    head = await _get(client, me, "oncall")
    assert (head["value"], head["valid_at"], head["version"]) == (A, None, out["head_version"])
    assert await _held(client, me, "oncall", 15) == B


async def test_second_correction_inside_first(client, me) -> None:
    """Fails when a correction inside another stops the outer one deciding around it."""
    await _set(client, me, "oncall", valid_at=_ago(40))
    await _amend(client, me, "oncall", B, 30, 10)
    await _amend(client, me, "oncall", C, 25, 20)
    held = [await _held(client, me, "oncall", day) for day in (35, 27, 22, 15, 5)]
    assert held == [A, B, C, B, A]


async def test_needs_live_head(client, me, ch_client) -> None:
    """Fails when an amend writes to a key with no live head (one never written, one
    deleted), or stores under another key the text a delete refused."""
    span = {"valid_from": _ago(20), "valid_to": _ago(10)}
    out = await _ok(client, me, "memory.amend", memory_key="never", value=B, **span)
    assert (out["amended"], out["reason"], out["correction_version"]) == (False, "not_found", None)
    await _set(client, me, "gone")
    await _ok(client, me, "memory.delete", agent=AGENT, memory_key="gone")
    out = await _ok(client, me, "memory.amend", memory_key="gone", value=B, **span)
    assert (out["amended"], out["reason"], out["head_version"]) == (False, "not_found", None)
    # The sentinel: a write after the refused ones is in, and the deleted key holds no more.
    # The delete refuses its text: an amend stores it no more than memory.set does.
    forgotten = await _post(client, me, "memory.set", agent=AGENT, memory_key="again", value=A)
    await _set(client, me, "sentinel", "the on-call owner is D")
    r = await _post(client, me, "memory.amend", memory_key="sentinel", value=A, **span)
    assert r.status_code == forgotten.status_code == 422, r.text
    assert r.json()["detail"] == forgotten.json()["detail"]
    await _amend(client, me, "sentinel", B, 20, 10)
    await _mirrored(ch_client, me, "sentinel", 3)
    rows = await asyncio.to_thread(_mirror, ch_client, me, "gone")
    assert [r["value"] for r in rows if r["value"] == B] == [] and len(rows) == 2


async def test_ambiguous_key_refused(client, me) -> None:
    """Fails when a key live under two identity tuples is amended instead of refused."""
    await _set(client, me, "shared-key", agent="one")
    await _set(client, me, "shared-key", "another text entirely", agent="two")
    span = {"valid_from": _ago(20), "valid_to": _ago(10)}
    r = await _post(client, me, "memory.amend", memory_key="shared-key", value=B, **span)
    assert r.status_code == 409, r.text
    detail = r.json()["detail"]
    assert detail["code"] == "AMBIGUOUS_KEY" and len(detail["candidates"]) == 2
    narrowed = await _ok(
        client, me, "memory.amend", memory_key="shared-key", value=B, agent="two", **span
    )
    assert narrowed["amended"]


async def _refused_span(
    client: httpx.AsyncClient,
    me: dict[str, str],
    ch: Any,
    span: dict[str, datetime],
    names: str,
    **head: Any,
) -> None:
    """The span is refused with 422 naming its rule and writes nothing: after a sentinel
    amend the mirror holds the head and the sentinel's two rows."""
    await _set(client, me, "oncall", valid_at=_ago(30), **head)
    r = await _post(client, me, "memory.amend", memory_key="oncall", value=C, **span)
    assert r.status_code == 422, r.text
    detail = r.json()["detail"]
    assert detail["code"] == "VALIDATION_FAILED" and names in detail["message"], detail
    await _amend(client, me, "oncall", B, 20, 10)
    rows = await _mirrored(ch, me, "oncall", 3)
    assert [r["value"] for r in rows] == [A, B, A]


async def test_span_in_future_refused(client, me, ch_client) -> None:
    span = {"valid_from": _ago(20), "valid_to": _now() + timedelta(days=1)}
    await _refused_span(client, me, ch_client, span, "future")


async def test_span_past_head_end_refused(client, me, ch_client) -> None:
    span = {"valid_from": _ago(20), "valid_to": _ago(2)}
    await _refused_span(client, me, ch_client, span, "own end", valid_to=_ago(5))


@pytest.mark.parametrize("days", [(15, 15), (10, 20)])
async def test_empty_span_refused(client, me, ch_client, days: tuple[int, int]) -> None:
    span = {"valid_from": _ago(days[0]), "valid_to": _ago(days[1])}
    await _refused_span(client, me, ch_client, span, "empty")


async def test_if_match_conflict(client, me) -> None:
    """Fails when an amend lands over a head whose hash is not the one the caller holds."""
    first = await _set(client, me, "oncall", valid_at=_ago(30))
    span = {"valid_from": _ago(20), "valid_to": _ago(10)}
    body = {"memory_key": "oncall", "value": B, **span}
    r = await _post(client, me, "memory.amend", **body, if_match_sha256="0" * 64)
    assert r.status_code == 409, r.text
    detail = r.json()["detail"]
    assert detail["code"] == "PRECONDITION_FAILED"
    assert detail["current_sha256"] == first["content_sha256"]
    assert await _held(client, me, "oncall", 15) == A
    out = await _ok(client, me, "memory.amend", **body, if_match_sha256=first["content_sha256"])
    assert out["amended"] and await _held(client, me, "oncall", 15) == B


async def test_refused_value_refused(client, admin, me) -> None:
    """Fails when an amend stores a text memory.set refuses in the namespace."""
    phrase = f"never-amend-{uuid.uuid4().hex[:8]}"
    await _set(client, me, "oncall", valid_at=_ago(30))
    await _ok(
        admin,
        me,
        "blacklist.add",
        pattern=phrase,
        pattern_type="substring",
        scope="namespace",
        reason="consent",
        created_by="admin",
    )

    async def set_refused() -> bool:
        r = await _post(client, me, "memory.set", agent=AGENT, memory_key="probe", value=phrase)
        return r.status_code == 422

    await eventually(set_refused, description="memory.set to refuse the phrase")
    span = {"valid_from": _ago(20), "valid_to": _ago(10)}
    r = await _post(
        client, me, "memory.amend", memory_key="oncall", value=f"it was {phrase}", **span
    )
    assert (r.status_code, r.json()["detail"]["code"]) == (422, "BLACKLISTED"), r.text
    assert await _held(client, me, "oncall", 15) == A


async def test_locked_key_refused(client, me) -> None:
    """Fails when an amend writes under a lock that refuses a changed value."""
    await _set(client, me, "oncall", valid_at=_ago(30))
    await _ok(client, me, "memory.lock", agent=AGENT, memory_key="oncall", reason="frozen")
    span = {"valid_from": _ago(20), "valid_to": _ago(10)}
    r = await _post(client, me, "memory.amend", memory_key="oncall", value=B, **span)
    assert (r.status_code, r.json()["detail"]["code"]) == (423, "LOCKED"), r.text
    assert await _held(client, me, "oncall", 15) == A


async def test_expired_head_refused(client, me) -> None:
    """Fails when an amend writes over a head whose expiry has passed."""
    await _set(client, me, "oncall", valid_at=_ago(30))
    await _ok(client, me, "memory.touch", agent=AGENT, memory_key="oncall", ttl_seconds=1)

    async def expired() -> bool:
        return not (await _get(client, me, "oncall"))["found"]

    await eventually(expired, description="the head to expire")
    span = {"valid_from": _ago(20), "valid_to": _ago(10)}
    r = await _post(client, me, "memory.amend", memory_key="oncall", value=B, **span)
    assert (r.status_code, r.json()["detail"]["code"]) == (409, "EXPIRED"), r.text


async def test_actor_and_source_class_set(
    client, me, ch_client, control_plane_url: str, mint_test_token: Any
) -> None:
    """Fails when the correction is not the caller's row with the class of the caller's
    trace, or the head's copy is not the head's writer's."""
    token = mint_test_token(org=me["org"], namespaces=["*"], subject="first-writer@loom.test")
    async with httpx.AsyncClient(
        base_url=control_plane_url, headers={"Authorization": f"Bearer {token}"}, timeout=120
    ) as first_writer:
        await _set(first_writer, me, "oncall", valid_at=_ago(30), source_class="external")
    out = await _amend(client, me, "oncall", B, 20, 10, source_trace="conversation:t1")
    head, correction, copy = await _mirrored(ch_client, me, "oncall", 3)
    assert correction["version"] == out["correction_version"]
    assert head["actor"].endswith("first-writer@loom.test")
    assert correction["actor"].endswith(me["subject"])
    assert (correction["source_class"], correction["source_trace"]) == (
        "extracted",
        "amend:conversation:t1",
    )
    assert (copy["actor"], copy["source_class"]) == (head["actor"], "external")
    r = await _post(
        client,
        me,
        "memory.set",
        agent=AGENT,
        memory_key="forged",
        value="x",
        source_trace="amend:conversation:t1",
    )
    assert r.status_code == 422, "a plain write stored the marker of a bounded correction"


async def test_amend_is_audited(client, me, ch_client) -> None:
    """Fails when the call leaves other than one audit row, or the row lacks a version, or
    holds the corrected text or its hash."""
    await _set(client, me, "oncall", valid_at=_ago(30))
    out = await _amend(client, me, "oncall", B, 20, 10, reason="roster fix")

    def audit() -> list[str]:
        r = ch_client.query(
            "SELECT subject FROM loom.audit_log WHERE org = {org:String}"
            " AND namespace = {ns:String} AND event_type = 'memory.amend'",
            parameters={"org": me["org"], "ns": me["namespace"]},
        )
        return [str(row[0]) for row in r.result_rows]

    async def audited() -> list[str]:
        return await asyncio.to_thread(audit)

    rows = await eventually(audited, description="the amend's audit row")
    assert len(rows) == 1 and B not in rows[0] and out["content_sha256"] not in rows[0]
    subject = json.loads(rows[0])
    for field in ("correction_version", "head_version", "memory_id"):
        assert subject[field] == out[field], field
    assert (subject["reason"], subject["amended"], subject["source_class"]) == (
        "roster fix",
        True,
        "asserted",
    )
    assert subject["valid_to"] > subject["valid_from"] and "value" not in subject


async def test_stamps_fall_in_one_microsecond(client, me) -> None:
    """Fails when some record time holds the correction without the head's copy."""
    await _set(client, me, "oncall", valid_at=_ago(30))
    out = await _amend(client, me, "oncall", B, 20, 10)
    c, h = out["correction_version"], out["head_version"]
    assert c // 1000 == h // 1000
    at, earlier = bound_time(c), _before(c)
    assert record_bound_ns(earlier) < c and record_bound_ns(at) >= h
    assert await _held(client, me, "oncall", 15, known_as_of=earlier) == A
    assert (await _get(client, me, "oncall", known_as_of=earlier))["version"] < c
    assert await _held(client, me, "oncall", 15, known_as_of=at) == B
    assert (await _get(client, me, "oncall", known_as_of=at))["version"] == h


async def test_rollback_to_a_correction_is_an_ordinary_row(client, admin, me, ch_client) -> None:
    """Fails when the row a rollback writes from a correction still carries the marker:
    it would be the key's head and read as a bounded correction."""
    authority = str((await client.get("/v1/health")).json()["storage_authority"])
    if authority != "clickhouse":
        pytest.skip("the history is written straight into ClickHouse, the authority it needs")
    first = await _set(client, me, "oncall", valid_at=_ago(30))
    await _mirrored(ch_client, me, "oncall", 1)
    full = ch_client.query(
        "SELECT org, namespace, agent, user_id, session_id, memory_key, memory_id, memory_type,"
        " value, content_sha256, version, created_at, updated_at, actor, source_class, valid_at"
        " FROM loom.memory_versions WHERE org = {org:String} AND memory_key = 'oncall'"
        " AND version = {v:UInt64} LIMIT 1",
        parameters={"org": me["org"], "v": first["version"]},
    )
    stored = dict(zip(full.column_names, full.result_rows[0], strict=True))
    # A correction alone at its stamp, as a record time between two writes holds it.
    lone = {
        **stored,
        "version": first["version"] + 1_000_000,
        "value": json.dumps(B),
        "source_trace": "amend:conversation:t1",
        "valid_at": _naive(_ago(20)),
        "valid_to": _naive(_ago(10)),
    }
    later = {
        **stored,
        "version": first["version"] + 3_000_000,
        "source_trace": "",
        "valid_to": None,
    }
    for row in (lone, later):
        ch_client.insert("loom.memory", [list(row.values())], column_names=list(row))
    back = await _ok(
        admin,
        me,
        "namespace.rollback",
        as_of=bound_time(lone["version"]),
        dry_run=False,
        memory_keys=["oncall"],
    )
    assert back["reinstate"] == 1, back
    rows = await _mirrored(ch_client, me, "oncall", 4)
    assert (rows[-1]["value"], rows[-1]["source_trace"]) == (B, "conversation:t1")
    assert rows[-1]["version"] > later["version"]


@pytest.mark.parametrize("removal", ["redaction", "user_erasure", "namespace_erasure"])
async def test_erased_or_redacted_correction_is_never_served(
    client, admin, me, removal: str
) -> None:
    """Fails when a read about a date inside the span returns the corrected text after
    the correction's version was redacted, or its user or namespace erased."""
    user = f"alice-{uuid.uuid4().hex[:6]}"
    who = {"user_id": user}
    await _set(client, me, "oncall", valid_at=_ago(30), **who)
    out = await _amend(client, me, "oncall", B, 20, 10)
    asked = {"agent": AGENT, "memory_key": "oncall", "as_of": _ago(15), **who}
    assert (await _ok(client, me, "memory.get", **asked))["value"] == B
    if removal == "redaction":
        await _ok(
            admin,
            me,
            "memory.redact",
            memory_id=out["memory_id"],
            version=out["correction_version"],
            reason="leak",
        )
    else:
        by_user = removal == "user_erasure"
        await _ok(
            admin,
            me,
            "erasure.request",
            scope_type="user_id" if by_user else "namespace",
            scope_value=user if by_user else me["namespace"],
            requester="ops@loom.test",
        )
    r = await _post(client, me, "memory.get", **asked)
    assert r.status_code == 200, r.text
    assert B not in r.text
    got = r.json()
    if removal == "redaction":
        assert (got["verdict"], got["value"]) == ("redacted", None)
    else:
        never = await _post(client, me, "memory.get", **{**asked, "memory_key": "never-held"})
        assert (got["found"], got["verdict"]) == (False, never.json()["verdict"])


_WRITERS = 5
_CALLS = 500


def _model(first: dict[str, Any], start: datetime, acks: list[dict[str, Any]]) -> list[Any]:
    """The versions the acknowledged writes left, by the rule each write follows: an
    update writes the head's next text at the head's stated start; an amend writes the
    correction and, two stamps above, the head's text, starting at the span's end when
    the span ends after the head's start."""

    def row(version: int, text: str, valid_at: datetime, valid_to: Any, trace: str) -> Any:
        return SimpleNamespace(
            version=version,
            text=text,
            valid_at=valid_at,
            valid_to=valid_to,
            source_trace=trace,
            invalid_at=None,
            tombstoned_at=None,
            expires_at=None,
            temporal_anchor=None,
            created_at=start,
            status="active",
            redacted_at=None,
            redaction_reason="",
        )

    text, rows = A, [row(first["version"], A, start, None, "")]
    for ack in sorted(acks, key=lambda a: a["version"]):
        if "span" not in ack:
            text = ack["text"]
            rows.append(row(ack["version"], text, start, None, ""))
            continue
        begin, end = ack["span"]
        rows.append(row(ack["version"], ack["text"], begin, end, "amend:"))
        start = max(start, end)
        rows.append(row(ack["version"] + 2, text, start, None, ""))
    return rows


@pytest.mark.slow
async def test_five_writers_amend_and_revise_one_key(
    me, ch_client, control_plane_url: str, mint_test_token: Any
) -> None:
    """Five callers send 500 amends and updates of one key. Fails when the head is not
    the newest row, the mirror misses a written row, a read at another time differs
    from the rule applied to the versions of the acknowledged writes that a read counts,
    a cut answer does not name its gap `cut` or another answer names it, or no read is
    cut."""
    # A token that outlasts the run on a slow host.
    token = mint_test_token(org=me["org"], namespaces=["*"], ttl_seconds=7200)
    async with httpx.AsyncClient(
        base_url=control_plane_url, headers={"Authorization": f"Bearer {token}"}, timeout=120
    ) as client:
        await _five_writers(client, me, ch_client)


async def _five_writers(client: httpx.AsyncClient, me: dict[str, str], ch_client: Any) -> None:
    start = _ago(100)
    first = await _set(client, me, "oncall", valid_at=start)
    rng = random.Random(9)
    plan = []
    for n in range(_CALLS):
        if rng.random() < 0.5:
            plan.append({"text": f"revision {n} of the owner"})
        else:
            begin = rng.randint(10, 95)
            span = (_ago(begin), _ago(begin - rng.randint(1, 9)))
            plan.append({"text": f"correction {n} of the owner", "span": span})
    queue, acks = iter(plan), []

    async def writer() -> None:
        for call in queue:
            if "span" in call:
                span = {"valid_from": call["span"][0], "valid_to": call["span"][1]}
                op, body = "memory.amend", {"memory_key": "oncall", "value": call["text"], **span}
            else:
                op, body = "memory.update", {"memory_key": "oncall", "value": call["text"]}
            while True:
                r = await _post(client, me, op, **body)
                if r.status_code != 503:
                    break
                assert r.json()["detail"]["code"] == "ADMISSION_CONTENDED", r.text
            assert r.status_code == 200, f"{op}: {r.status_code} {r.text[:300]}"
            out = r.json()
            assert out.get("amended") or out.get("updated"), out
            acks.append({**call, "version": out.get("correction_version") or out["new_version"]})

    await asyncio.gather(*(writer() for _ in range(_WRITERS)))
    assert len(acks) == _CALLS
    model = _model(first, start, acks)
    rows = await _mirrored(ch_client, me, "oncall", len(model))
    stored = {r["version"]: r["value"] for r in rows}
    missing = [m.version for m in model if stored.get(m.version) != m.text]
    assert not missing, f"the mirror misses {len(missing)} written rows: {missing[:5]}"
    head = await _get(client, me, "oncall")
    assert head["version"] == max(stored) == model[-1].version
    assert head["value"] == model[-1].text
    records = [None, *(bound_time(a["version"]) for a in rng.sample(acks, 6))]
    newest_first = sorted(model, key=lambda m: m.version, reverse=True)
    cut_reads = 0
    for known in records:
        record_ns = record_bound_ns(known) if known else model[-1].version
        # A read counts the key's newest versions at or below the record time, up to
        # `VERSIONS_PER_KEY`, and this key holds more: the rule is applied to the ones
        # a read counts, and an answer an older one could change names the gap `cut`.
        counted = [m for m in newest_first if m.version <= record_ns][:VERSIONS_PER_KEY]
        full = len(counted) >= VERSIONS_PER_KEY
        for day in rng.sample(range(1, 100), 12):
            want = decide(
                counted, record_ns, _ago(day), served=None, ends_apply=False, truncated=full
            )
            fields = {"known_as_of": known} if known else {}
            out = await _get(client, me, "oncall", as_of=_ago(day), **fields)
            got = out["value"] if out["verdict"] == "value" else out["verdict"]
            expected = want.row.text if want.verdict == "value" else want.verdict
            assert got == expected, (day, known)
            gaps = {gap["reason"] for gap in out["coverage"]["gaps"]}
            assert ("cut" in gaps) == want.cut, (day, known, out["coverage"])
            cut_reads += want.cut
    # With no cut read, the comparison above holds as False == False on every read.
    assert cut_reads, "no read was cut: the plan leaves too few versions of the key"
