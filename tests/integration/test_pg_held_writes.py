"""Held writes on the Postgres authority (`loom.memory_held_writes`,
docs/architecture/storage-authority.md#held-writes): what a hold stores and answers, its
replay, its bounds, and what an erasure and a redaction leave of it. The holds are made
in this process, through `pg_held.hold`; the reads go through the server under test."""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any

import pytest

from server.core.hashing import sha256_value
from server.memory.store import pg_held
from tests.integration.test_pg_authority import _set
from tests.integration.test_pg_authority import call as call
from tests.integration.test_pg_authority import org as org
from tests.integration.test_pg_authority import pg_authority as pg_authority
from tests.integration.test_pg_authority import pg_conn as pg_conn


@pytest.fixture(autouse=True)
async def _own_pool(pg_authority: str, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[None]:
    """This process's pool, closed after each test: each runs on its own event loop.
    Holding is off by default; the bounds here are the ones a deployment would set."""
    from server.core import pg
    from server.settings import settings

    monkeypatch.setattr(settings, "pg_held_writes_per_namespace", 1000)
    monkeypatch.setattr(settings, "pg_held_writes_per_org", 10000)
    yield
    await pg.close_pool()


def _write(
    org: str,
    ns: str,
    key: str,
    value: str,
    *,
    user_id: str = "-",
    agent: str = "a",
    operation: str = "memory.set",
) -> pg_held.HeldWrite:
    return pg_held.HeldWrite(
        key=(org, ns, agent, user_id, "-", key),
        operation=operation,
        request=_set(ns, key, value, org=org, user_id=user_id),
        principal={"subject": "sa:writer", "org": org},
        actor="service:writer",
        source_class="asserted",
        content_sha256=sha256_value(value),
        reason="embedder_unreachable",
    )


async def _held(write: pg_held.HeldWrite) -> pg_held.Held:
    held = await pg_held.hold(write, {})
    assert held is not None
    return held


async def _held_rows(pg_conn: Any, org: str) -> list[dict[str, Any]]:
    rows = await pg_conn.fetch(
        "SELECT namespace, user_id, memory_key, verdict, detail, request, base_seq, "
        "memory_id::text AS memory_id "
        "FROM loom.memory_held_writes WHERE org = $1 ORDER BY held_at",
        org,
    )
    return [dict(r) for r in rows]


async def test_a_held_write_is_stored_beside_the_head_it_was_held_over(
    call: Any, pg_conn: Any, org: str
) -> None:
    """The held row names the key's head seq; memory.get keeps serving the head and adds
    the held version, a key with no head answers not found with one, and held_status
    answers it as held. Nothing is published: no revision, no delivery."""
    ns = f"held-{uuid.uuid4().hex[:8]}"
    first = await call("memory.set", _set(ns, "k", "the dog is Biscuit"))
    assert first.status_code == 200, first.text
    revisions = await pg_conn.fetchval(
        "SELECT count(*) FROM loom.memory_revisions WHERE org = $1", org
    )
    head = await pg_conn.fetchrow(
        "SELECT seq, memory_id::text AS memory_id FROM loom.memory_current "
        "WHERE org = $1 AND namespace = $2",
        org,
        ns,
    )
    over = await _held(_write(org, ns, "k", "the dog is Rex"))
    fresh = await _held(_write(org, ns, "new", "a new fact"))

    rows = await _held_rows(pg_conn, org)
    assert [(r["memory_key"], r["base_seq"], r["memory_id"], r["verdict"]) for r in rows] == [
        ("k", head["seq"], head["memory_id"], "held"),
        ("new", 0, None, "held"),
    ]
    assert (
        await pg_conn.fetchval("SELECT count(*) FROM loom.memory_revisions WHERE org = $1", org)
        == revisions
    )

    got = (await call("memory.get", {"namespace": ns, "agent": "a", "memory_key": "k"})).json()
    assert got["found"] and got["value"] == "the dog is Biscuit"
    assert got["held_version"]["held_id"] == over.held_id
    assert got["held_version"]["content_sha256"] == sha256_value("the dog is Rex")
    missing = (
        await call("memory.get", {"namespace": ns, "agent": "a", "memory_key": "new"})
    ).json()
    assert not missing["found"] and missing["held_version"]["held_id"] == fresh.held_id
    plain = (await call("memory.get", {"namespace": ns, "agent": "a", "memory_key": "x"})).json()
    assert "held_version" not in plain

    status = (await call("memory.held_status", {"held_id": over.held_id})).json()
    assert status["found"] and (status["status"], status["memory_key"]) == ("held", "k")
    assert status["reason"] == "embedder_unreachable"
    unknown = (await call("memory.held_status", {"held_id": str(uuid.uuid4())})).json()
    assert unknown == {**unknown, "found": False}


async def test_another_orgs_held_write_is_not_found(
    call: Any, control_plane_url: str, mint_test_token: Any, org: str
) -> None:
    import httpx

    ns = f"held-{uuid.uuid4().hex[:8]}"
    held = await _held(_write(org, ns, "k", "v"))
    other = mint_test_token(org=f"{org}-x", namespaces=["*"], roles=["writer"])
    async with httpx.AsyncClient(base_url=control_plane_url, timeout=30) as c:
        r = await c.post(
            "/v1/memory.held_status",
            json={"org": f"{org}-x", "held_id": held.held_id},
            headers={"Authorization": f"Bearer {other}"},
        )
    assert r.status_code == 200 and r.json()["found"] is False


async def test_a_hold_stores_its_answer_under_the_requests_idempotency_key(
    pg_conn: Any, org: str
) -> None:
    """The claimed key holds the held answer once the hold commits, so a retry replays it;
    a claim a retry took over (another token) refuses the hold and stores nothing."""
    from server.core import idempotency
    from server.memory.store.pg_memory import IdempotencyFenced

    ns = f"held-{uuid.uuid4().hex[:8]}"
    await pg_conn.execute(
        "INSERT INTO loom.idempotency (org, key_hash, subject, operation, request_digest, "
        "state, lease_until, expires_at) VALUES ($1, 'k1', 's', 'memory.set', 'd', "
        "'running', now() + interval '1 minute', now() + interval '1 day'), "
        "($1, 'k2', 's', 'memory.set', 'd', 'running', now() + interval '1 minute', "
        "now() + interval '1 day')",
        org,
    )
    idempotency._bound.set((org, "k1", 1))
    idempotency._bound_op.set("memory.set")
    try:
        held = await pg_held.hold(_write(org, ns, "k", "v"), {"admission": "held", "version": 0})
        assert held is not None
        idempotency._bound.set((org, "k2", 7))  # a retry took this key over
        with pytest.raises(IdempotencyFenced):
            await pg_held.hold(_write(org, ns, "k2", "v2"), {"admission": "held"})
    finally:
        idempotency.unbind()
    replay = await idempotency.check_owned(
        idempotency.Scope(org=org, key="k1", subject="s"), "memory.set", "d"
    )
    assert replay.hit is not None
    assert replay.hit.body == {"admission": "held", "version": 0, "held_id": held.held_id}
    assert [r["memory_key"] for r in await _held_rows(pg_conn, org)] == ["k"]


async def test_past_a_bound_a_hold_stores_nothing(
    pg_conn: Any, org: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from server.settings import settings

    monkeypatch.setattr(settings, "pg_held_writes_per_namespace", 1)
    monkeypatch.setattr(settings, "pg_held_writes_per_org", 2)
    a, b = f"held-{uuid.uuid4().hex[:8]}", f"held-{uuid.uuid4().hex[:8]}"
    await _held(_write(org, a, "k1", "v"))
    assert await pg_held.hold(_write(org, a, "k2", "v"), {}) is None
    await _held(_write(org, b, "k1", "v"))
    assert await pg_held.hold(_write(org, f"held-{uuid.uuid4().hex[:8]}", "k1", "v"), {}) is None
    assert len(await _held_rows(pg_conn, org)) == 2


async def test_an_erasure_removes_the_held_writes_of_its_scope_only(pg_conn: Any, org: str) -> None:
    """A namespace erasure takes the namespace's held writes, a user erasure the user's in
    every namespace; the residue census counts them and reads zero after."""
    from server.erasure.store import steps_pg

    a, b, c = (f"held-{uuid.uuid4().hex[:8]}" for _ in range(3))
    await _held(_write(org, a, "k", "v"))
    await _held(_write(org, b, "k", "v", user_id="u1"))
    await _held(_write(org, c, "k", "v", user_id="u1"))
    await _held(_write(org, a, "k", "v", user_id="u1"))
    await _held(_write(org, b, "k", "v", user_id="u2"))
    before = await steps_pg.pg_residue(org, "namespace", [a])
    assert before["pg:loom.memory_held_writes"] == 2

    await steps_pg.delete_pg_memory_by_namespace(org, a)
    assert sorted((r["namespace"], r["user_id"]) for r in await _held_rows(pg_conn, org)) == sorted(
        [(b, "u1"), (b, "u2"), (c, "u1")]
    )
    await steps_pg.delete_pg_memory_by_user(org, "u1")
    assert [(r["namespace"], r["user_id"]) for r in await _held_rows(pg_conn, org)] == [(b, "u2")]
    assert (await steps_pg.pg_residue(org, "namespace", [a]))["pg:loom.memory_held_writes"] == 0
    assert (await steps_pg.pg_residue(org, "user_id", "u1"))["pg:loom.memory_held_writes"] == 0
    assert await steps_pg.pg_holds_namespace(org, b)


async def test_a_hold_waits_out_an_erasure_of_its_scope(
    pg_conn: Any, org: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """While an erasure holds its scope's admission lock, a hold in the scope waits (here
    past a short lock timeout, the 503 a commit answers); after it, the hold stores."""
    from server.core.pg import PostgresUnavailableError
    from server.memory.store import refusals
    from server.settings import settings

    monkeypatch.setattr(settings, "pg_commit_lock_timeout_ms", 300)
    ns = f"held-{uuid.uuid4().hex[:8]}"
    async with pg_conn.transaction():
        await refusals.lock_postgres(pg_conn, [], erasure=("namespace", org, ns))
        with pytest.raises(PostgresUnavailableError):
            await pg_held.hold(_write(org, ns, "k", "v"), {})
        assert await _held_rows(pg_conn, org) == []
    await _held(_write(org, ns, "k", "v"))
    assert len(await _held_rows(pg_conn, org)) == 1


async def test_text_an_erasure_refused_is_not_held(call: Any, pg_conn: Any, org: str) -> None:
    """A namespace erasure refuses its text: a hold of it is refused as its commit would
    be, and nothing is stored."""
    from server.core.errors import ValidationError
    from server.erasure.store import steps_pg

    ns = f"held-{uuid.uuid4().hex[:8]}"
    stored = await call("memory.set", _set(ns, "k", "the safe code is 4711 for the vault"))
    assert stored.status_code == 200, stored.text
    await steps_pg.delete_pg_memory_by_namespace(org, ns)
    with pytest.raises(ValidationError):
        await pg_held.hold(_write(org, ns, "k", "the safe code is 4711 for the vault"), {})
    assert await _held_rows(pg_conn, org) == []
    await _held(_write(org, ns, "k", "an unrelated new fact about the garden"))


async def test_a_redaction_refuses_a_held_write_of_the_redacted_text(
    call: Any, pg_conn: Any, org: str
) -> None:
    """A held write of the redacted version's text is refused and its request cleared; a
    held write of other text to the key stays held."""
    from server.memory.store import pg_memory

    ns = f"held-{uuid.uuid4().hex[:8]}"
    first = (await call("memory.set", _set(ns, "k", "the safe code is 4711"))).json()
    second = (await call("memory.set", _set(ns, "k", "the safe code changed"))).json()
    same = await _held(_write(org, ns, "k", "the safe code is 4711"))
    other = await _held(_write(org, ns, "k", "the safe code is 9000"))
    await pg_memory.redact(
        (org, ns, "a", "-", "-", "k"),
        first["memory_id"],
        int(first["version"]),
        when=datetime.now(UTC),
        reason_blob="",
        head=(second["memory_id"], int(second["version"])),
    )
    rows = {
        r["held_id"]: dict(r)
        for r in await pg_conn.fetch(
            "SELECT held_id::text AS held_id, verdict, detail, request FROM "
            "loom.memory_held_writes WHERE org = $1",
            org,
        )
    }
    assert (rows[same.held_id]["verdict"], rows[same.held_id]["detail"]) == ("refused", "redacted")
    assert rows[same.held_id]["request"] == {}
    assert rows[other.held_id]["verdict"] == "held"
    assert "9000" in str(rows[other.held_id]["request"])
    status = (await call("memory.held_status", {"held_id": same.held_id})).json()
    assert (status["status"], status["detail"]) == ("refused", "redacted")


async def test_with_the_default_bounds_nothing_is_held(monkeypatch: pytest.MonkeyPatch) -> None:
    from server.memory.app import held_writes
    from server.settings import Settings, settings

    assert held_writes.holding()
    for name in ("pg_held_writes_per_namespace", "pg_held_writes_per_org"):
        monkeypatch.setattr(settings, name, Settings.model_fields[name].default)
    assert not held_writes.holding()


async def test_a_revision_is_held_only_over_the_head_it_read(
    call: Any, pg_conn: Any, org: str
) -> None:
    """A commit that lands between an update's read and its hold moves the head: the
    revision is not held over it, as its own commit would have been refused."""
    from dataclasses import replace

    ns = f"held-{uuid.uuid4().hex[:8]}"
    first = (await call("memory.set", _set(ns, "k", "the dog is Biscuit"))).json()
    moved = await call("memory.set", _set(ns, "k", "the dog is Rex"))
    assert moved.status_code == 200, moved.text
    revision = replace(
        _write(org, ns, "k", "the dog is Max", operation="memory.update_by_id"),
        over_version=int(first["version"]),
    )
    assert await pg_held.hold(revision, {}) is None
    assert await _held_rows(pg_conn, org) == []
    current = replace(revision, over_version=int(moved.json()["version"]))
    await _held(current)
    assert [r["memory_key"] for r in await _held_rows(pg_conn, org)] == ["k"]


async def test_a_delete_supersedes_the_keys_held_writes_and_clears_them(
    call: Any, pg_conn: Any, org: str
) -> None:
    """Every held write of the key under the deleter's user and session, any agent's, as
    `held_version` shows them; a key with no head too. Other keys' stay held."""
    ns = f"held-{uuid.uuid4().hex[:8]}"
    assert (await call("memory.set", _set(ns, "k", "the safe code is 4711"))).status_code == 200
    held = await _held(_write(org, ns, "k", "the safe code is 9000"))
    by_b = await _held(_write(org, ns, "k", "the safe code is 1234", agent="b"))
    only_held = await _held(_write(org, ns, "new", "a key with no head yet"))
    other = await _held(_write(org, ns, "other", "unrelated"))
    for key in ("k", "new"):
        gone = await call("memory.delete", {"namespace": ns, "agent": "a", "memory_key": key})
        assert gone.status_code == 200, gone.text
    rows = {
        r["held_id"]: dict(r)
        for r in await pg_conn.fetch(
            "SELECT held_id::text AS held_id, verdict, detail, request FROM "
            "loom.memory_held_writes WHERE org = $1",
            org,
        )
    }
    for h in (held, by_b, only_held):
        assert (rows[h.held_id]["verdict"], rows[h.held_id]["detail"]) == ("superseded", "deleted")
        assert rows[h.held_id]["request"] == {}
    assert rows[other.held_id]["verdict"] == "held"
    status = (await call("memory.held_status", {"held_id": held.held_id})).json()
    assert status["status"] == "superseded"
    assert (await call("memory.held_status", {"held_id": other.held_id})).json()["status"] == "held"
    got = (await call("memory.get", {"namespace": ns, "agent": "a", "memory_key": "new"})).json()
    assert "held_version" not in got


async def test_held_version_is_the_newest_of_the_readers_user_any_agents(
    call: Any, org: str
) -> None:
    ns = f"held-{uuid.uuid4().hex[:8]}"
    await _held(_write(org, ns, "k", "older", user_id="u1"))
    newer = await _held(_write(org, ns, "k", "newer", user_id="u1", agent="b"))
    await _held(_write(org, ns, "k", "another user's", user_id="u2"))

    async def held_id(user_id: str) -> str | None:
        body = {"namespace": ns, "agent": "a", "user_id": user_id, "memory_key": "k"}
        got = (await call("memory.get", body)).json()
        return (got.get("held_version") or {}).get("held_id")

    assert await held_id("u1") == newer.held_id
    u2 = await held_id("u2")
    assert u2 not in (None, newer.held_id)
    assert await held_id("u3") is None


async def test_held_status_answers_outside_the_callers_namespaces_or_user_as_not_found(
    control_plane_url: str, mint_test_token: Any, org: str
) -> None:
    import httpx

    ns = f"held-{uuid.uuid4().hex[:8]}"
    held = await _held(_write(org, ns, "k", "v", user_id="u1"))
    tokens = {
        "namespace": (mint_test_token(org=org, namespaces=[ns], roles=["viewer"]), True),
        "another namespace": (
            mint_test_token(org=org, namespaces=[f"{ns}-x"], roles=["viewer"]),
            False,
        ),
        "its user": (
            mint_test_token(org=org, namespaces=[ns], roles=["viewer"], read_user_id="u1"),
            True,
        ),
        "another user": (
            mint_test_token(org=org, namespaces=[ns], roles=["viewer"], read_user_id="u2"),
            False,
        ),
    }
    async with httpx.AsyncClient(base_url=control_plane_url, timeout=30) as c:
        for name, (token, found) in tokens.items():
            r = await c.post(
                "/v1/memory.held_status",
                json={"org": org, "held_id": held.held_id},
                headers={"Authorization": f"Bearer {token}"},
            )
            assert r.status_code == 200, (name, r.text)
            assert r.json()["found"] is found, name
