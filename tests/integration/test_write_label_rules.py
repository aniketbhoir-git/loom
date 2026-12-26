"""The writer rules of a write's label against a real ClickHouse.

In this process, `label_for_write` (`server.memory.app.labels`) over the run records and
label state the store holds: a bot's token read that its run leaves out, a person's run
read where the target, a namespace or a collection, labels people's writes, refused while
it lost reads and not read once the setting is off, a write for
one person carrying that person's entry, a working namespace read in place of itself, and
a user erasure that leaves no label set or run read naming the person, in either form of
the entry, with no residue the census counts.

Through the ops, over HTTP and MCP in this process on a server that requires a token: a
bot's `memory.set` from a run that read for one person is stored in the target's derived
shadow as that person's row, and served to the person and to that bot reading for the
person alone, under the id bound and past it, where the label sets are read in a subquery;
such rows of a person whose login handle has capitals are stored under the handle as the
directory spells it, and a user erasure under it deletes them with no residue;
`namespace.register` turns `label_person_writes` on over HTTP and is refused over MCP, and
a person's write there then carries what their run read, until the run lost reads,
whether the read whose record failed was served in the same run or the marker was found,
and a personal agent's write there that declares nothing is refused naming the setting;
a bot's write audits what its token run read beyond its run (`token_run_excluded`) and
what a declared-complete label leaves out (`excluded_reads`). The ops cases read the
stored rows from ClickHouse, so they skip under the Postgres authority, whose erasure of
both entry forms `test_label_sets_pg.py` runs.
"""

from __future__ import annotations

import asyncio
import json
import uuid
from collections.abc import AsyncIterator, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
import pytest_asyncio

from server.auth import machines, namespace_labels
from server.auth.namespace_labels import NamespaceLabelFacts
from server.core import ch, instances, label_scope, pg
from server.core.datetimes import naive_utc_now
from server.core.errors import DerivationPendingError
from server.erasure.store import census, steps_labels, steps_ledgers
from server.erasure.store import mutations as erasure_mutations
from server.knowledge.api.models_knowledge import KnowledgeUpsertInput
from server.memory.app import labels, run_reads
from server.memory.domain.labels import Claims, principal_of
from server.memory.domain.run_reads import ServedEntry
from server.memory.store import label_sets
from server.observability import run_context
from server.settings import settings
from tests.integration import _in_process
from tests.integration._resources import grant_rows, register_rows, unique_org
from tests.integration.label_world import labelled_reads as labelled_reads

pytestmark = pytest.mark.asyncio

X = principal_of(Claims("sa:x", token_id="jti-x", is_service_account=True))
PERSON = principal_of(Claims("p1@example.com", token_id="jti-p", person="p1@example.com"))
P1 = principal_of(Claims("p1", token_id="jti-p1", person="p1"))
EXPERIMENTAL = SimpleNamespace(
    name="knowledge.upsert", maturity="experimental", input_model=KnowledgeUpsertInput
)


async def _no_machine(name: str, **_: Any) -> None:
    return None


async def _ready() -> bool:
    return True


@pytest.fixture
async def client(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[Any]:
    from server.core.ch import CHClient

    connected = CHClient()
    await connected.connect()
    monkeypatch.setattr(ch, "get_client", lambda: connected)
    monkeypatch.setattr(run_context, "claimed_run", lambda: "")
    monkeypatch.setattr(run_context, "current_session_run", lambda: "")
    monkeypatch.setattr(machines, "get", _no_machine)
    monkeypatch.setattr(namespace_labels, "label_writes_ready", _ready)
    monkeypatch.setattr(namespace_labels, "removals_ready", _ready)
    run_reads._families.clear()
    yield connected
    run_reads._families.clear()
    await connected.disconnect()


async def _read(org: str, key: str, p: Any, *names: str, audience: str = "") -> None:
    ident = run_reads.Ident(actor=p.subject)
    await run_reads.store.insert(
        [run_reads._row(org, key, "read", n, 0, audience, p, ident) for n in names]
    )


def _recording(org: str, p: Any, key: str) -> run_reads.Recording:
    return run_reads.Recording(org, p, run_reads.Ident(actor=p.subject), "", (key,))


async def _label(org: str, p: Any, *, audience: str = "", target: str = "c") -> Any:
    ctx = labels.WriteContext(org, target, EXPERIMENTAL, None, p, audience)
    return await labels.label_for_write(ctx, labels.Declared())


async def test_a_token_read_the_run_leaves_out_is_named_apart(
    client: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    org = unique_org("labels")
    monkeypatch.setattr(run_context, "claimed_run", lambda: "x0")
    await run_reads.begin(org, "x0", X)
    await _read(org, "run:x0", X, "c")
    await _read(org, "tok:jti-x::", X, "r1")
    got = await _label(org, X)
    assert (got.entries, got.token_run_excluded) == ((), ("r1",))


@pytest.mark.parametrize("target", ["c", "col-plans"])
async def test_a_persons_run_labels_their_write_where_the_target_asks(
    client: Any, monkeypatch: pytest.MonkeyPatch, target: str
) -> None:
    """A namespace and a collection alike: `collection.settings_set` stores the setting by
    the collection's name, which a write into the collection names as its target."""
    org = unique_org("labels")
    monkeypatch.setattr(run_context, "claimed_run", lambda: "p0")
    await run_reads.begin(org, "p0", PERSON)
    await _read(org, "run:p0", PERSON, "r1")
    assert (await _label(org, PERSON, target=target)).entries == ()
    person_writes = NamespaceLabelFacts(label_person_writes=True)
    await namespace_labels.put_settings(org, target, person_writes, set_by="admin")
    assert (await _label(org, PERSON, target=target)).entries == ("r1#0",)
    await run_reads._mark_incomplete(_recording(org, PERSON, "run:p0"))
    with pytest.raises(DerivationPendingError):
        await _label(org, PERSON, target=target)
    # Turned off, the run is not read: neither its reads nor what it lost.
    await namespace_labels.put_settings(org, target, NamespaceLabelFacts(), set_by="admin")
    assert (await _label(org, PERSON, target=target)).entries == ()


async def test_a_bots_write_for_one_person_carries_that_persons_entry(client: Any) -> None:
    org = unique_org("labels")
    await _read(org, "tok:jti-x::user:p1", X, "c", audience="user:p1")
    got = await _label(org, X, audience="user:p1")
    assert (got.entries, got.person) == (("user:p1/sa:x",), "p1")


async def test_a_working_namespace_passes_on_its_default_label(client: Any) -> None:
    org = unique_org("labels")
    working = NamespaceLabelFacts(default_label=("k",), working_for=("x",))
    await namespace_labels.put_settings(org, "w", working)
    assert await run_reads._entries(org, {"w"}, bot="x") == [ServedEntry("k", 0)]
    assert await run_reads._entries(org, {"w"}, bot="y") == [
        ServedEntry("k", 0),
        ServedEntry("w", 0),
    ]


async def test_a_user_erasure_finds_each_form_of_the_persons_entry(client: Any) -> None:
    org = unique_org("labels")
    # The spellings the directory ties to P1, lower-cased (`saga_steps.folded_spellings`).
    spellings = ["p1", "p1@example.com"]
    # P1 has no account here, so no verified email keys an entity record of theirs
    # (`saga_steps.census_contact_keys`).
    contact_keys: list[str] = []
    for set_id, entries in (
        (1, ["user:p1"]),
        (2, ["r1#0", "user:p1/sa:x"]),
        (3, ["user:p10/sa:x"]),
        (4, ["r1#0"]),
        # Declared under P1's address.
        (5, ["user:p1@example.com/sa:x"]),
        # Written by an older build from a run this build recorded, which appends `#0`.
        (6, ["user:p1#0"]),
        (7, ["r1#0", "user:p1/sa:x#0"]),
    ):
        await label_sets.insert_set(org, "c~derived", set_id, entries, actor="sa:x", held=None)
    # A bot's read of a row labelled for P1 names P1 among its subjects.
    await _read(org, "run:x0", X, "user:p1/sa:x", audience="user:p1")
    await _read(org, "run:x1", X, "r1")
    # The erasure is recorded after the reads: its census counts the reads up to then.
    with erasure_mutations.recorded_scope(datetime.now(UTC) + timedelta(seconds=1)):
        held = await census.table_residue(
            org, "user_id", "P1", ch=client, spellings=spellings, contact_keys=contact_keys
        )
        assert (held["loom.label_sets"], held["loom.run_reads"]) == (5, 1)
        assert await steps_labels.delete_label_sets_by_user(org, spellings) == 5
        await steps_ledgers.delete_run_reads_by_user(org, spellings)
        left = await census.table_residue(
            org, "user_id", "P1", ch=client, spellings=spellings, contact_keys=contact_keys
        )
    assert (left["loom.label_sets"], left["loom.run_reads"]) == (0, 0)
    rows = await client.query_all(
        "SELECT label_set_id FROM loom.label_sets FINAL WHERE org = {org:String}"
        " ORDER BY label_set_id",
        {"org": org},
    )
    assert [r["label_set_id"] for r in rows] == [3, 4]
    reads = await client.query_all(
        "SELECT DISTINCT run_key FROM loom.run_reads WHERE org = {org:String}", {"org": org}
    )
    assert [r["run_key"] for r in reads] == ["run:x1"]


# --- Through the ops --------------------------------------------------------------------

NS, KEY, DOC = "notes", "meeting_hours", "people/p1.md"
# A `namespace.register` body with no owner (""): an owner it names must be a person of the org.
REGISTER = {"namespace": NS, "owner_email": ""}
GATEWAY = "gateway"  # the trusted caller of this process (`trusted_callers`)
HANDLE = "Pat"  # a person whose login handle has capitals


@pytest_asyncio.fixture
async def served(
    monkeypatch: pytest.MonkeyPatch, labelled_reads: None
) -> AsyncIterator[tuple[Any, httpx.AsyncClient]]:
    """The real operations, gates, handlers and label scope over HTTP and MCP, on a server
    that requires a token and trusts `gateway`, in this process, beside this process's
    ClickHouse client; every replica runs this build."""
    if pg.enabled():
        pytest.skip("the cases read the stored rows from ClickHouse")
    from server.auth import revocation
    from server.auth.context import set_current_auth
    from server.transport import http as http_transport
    from server.transport import mcp as mcp_transport
    from server.transport.request_scope import HTTPApplication

    async def every_replica_current(ch: Any, migration: int) -> bool | None:
        return True  # this process sends no heartbeat

    # Open, as for a current fleet, without storing the real gate's deployment-wide key, which
    # later refuses a bot 503 `fleet_unread` in a process with no heartbeat.
    async def gate() -> str:
        return "open"

    monkeypatch.setattr(settings, "auth_required", True)
    monkeypatch.setattr(settings, "identity_provider", "")
    monkeypatch.setattr(settings, "trusted_callers", GATEWAY)
    monkeypatch.setattr(instances, "fleet_state", every_replica_current)
    monkeypatch.setattr(run_reads, "gate", gate)
    instances._fleet.clear()
    run_reads._families.clear()
    async with _in_process.stores() as store:
        await revocation.refresh()
        app = HTTPApplication()
        http_transport.attach(app)
        mcp_transport.attach(app)
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://test", timeout=60.0
        ) as http:
            yield store, http
    instances._fleet.clear()
    run_reads._families.clear()
    set_current_auth(None)


@dataclass(frozen=True)
class World:
    """An org whose namespace `notes` bot x writes and bot y reads; p1, a person who holds
    writer there and reads `r1`; p2, a person who reads `notes`; Pat, a person whose
    handle has capitals; the trusted caller `gateway`, strict, which may act for p1; and an
    admin of `notes`."""

    store: Any
    http: httpx.AsyncClient
    org: str
    x: str
    y: str
    p1: str
    gateway: str
    admin: str

    async def op(self, token: str, op: str, body: dict[str, Any], **headers: str) -> Any:
        sent = {"Authorization": f"Bearer {token}", **headers}
        return await self.http.post(f"/v1/{op}", json={"org": self.org, **body}, headers=sent)

    async def ok(self, token: str, op: str, body: dict[str, Any], **headers: str) -> Any:
        r = await self.op(token, op, body, **headers)
        assert r.status_code == 200, f"{op}: {r.status_code} {r.text[:400]}"
        return r.json()

    async def rows(self, table: str, key: str, value: str) -> list[dict[str, Any]]:
        """The stored rows of `table` whose `key` is `value`: their namespace, user and
        label."""
        return list(
            await self.store.query_all(
                f"SELECT namespace, user_id, input_namespaces FROM {table} FINAL"
                f" WHERE org = {{org:String}} AND {key} = {{v:String}}"
                " SETTINGS select_sequential_consistency = 1",
                {"org": self.org, "v": value},
            )
        )

    async def audited(self, key: str) -> dict[str, Any]:
        """The subject of the `memory.set` audit row of `key`, once it landed."""
        sql = (
            "SELECT subject FROM loom.audit_log WHERE org = {org:String}"
            " AND event_type = 'memory.set' AND JSONExtractString(subject, 'memory_key') = {k:String}"
            " SETTINGS select_sequential_consistency = 1"
        )
        for _ in range(50):
            row = await self.store.query_one(sql, {"org": self.org, "k": key})
            if row:
                return dict(json.loads(row["subject"]))
            await asyncio.sleep(0.2)
        raise AssertionError(f"no memory.set audit row of {key}")

    async def label_person_writes(self) -> int:
        row = await self.store.query_one(
            "SELECT label_person_writes FROM loom.namespace_label_settings FINAL"
            " WHERE org = {org:String} AND namespace = {ns:String}"
            " SETTINGS select_sequential_consistency = 1",
            {"org": self.org, "ns": NS},
        )
        return int(row["label_person_writes"]) if row else 0


@pytest_asyncio.fixture
async def world(served: tuple[Any, httpx.AsyncClient], mint_test_token: Any) -> World:
    from server.auth.jwt import mint_token

    store, http = served
    org, now = unique_org("write-label-rules"), naive_utc_now()
    account = {"org": org, "password_hash": "", "description": "", "tags": [], "active": True}
    account |= {"visibility": "private", "created_at": now, "updated_at": now}
    await register_rows(
        store,
        [
            {
                **account,
                "namespace": f"home-{p.lower()}",
                "owner_email": p,
                "contact_email": f"{p.lower()}@example.com",
            }
            for p in ("p1", "p2", HANDLE)
        ],
    )
    granted = {"status": "active", "granted_at": now, "granted_by": "ops", "revoked_at": None}
    held = ((NS, "p1", "writer"), ("r1", "p1", "viewer"), (NS, "p2", "viewer"))
    await grant_rows(
        store,
        [
            {"org": org, "namespace": ns, "subject": s, "role": r, "version": 1, **granted}
            for ns, s, r in held
        ],
    )
    return World(
        store=store,
        http=http,
        org=org,
        x=mint_test_token(org=org, namespaces=[NS], roles=["writer"], subject="sa:x"),
        y=mint_test_token(org=org, namespaces=[NS], roles=["viewer"], subject="sa:y"),
        p1=mint_test_token(
            org=org,
            namespaces=[NS, "r1"],
            roles=["writer"],
            subject="p1",
            is_service_account=False,
            session_id=f"s-{uuid.uuid4().hex[:8]}",
            first_party=True,
        ),
        gateway=mint_token(
            GATEWAY,
            org,
            [NS],
            [],
            ns_roles={NS: "viewer"},
            ttl_seconds=600,
            bot_flags={"acting_for": "strict"},
        ),
        admin=mint_test_token(org=org, namespaces=[NS], roles=["admin"], subject="sa:ops"),
    )


async def _run_for_p1(w: World, run: str) -> dict[str, str]:
    """Bot x's run `run`, which read `notes` for p1 alone; the header that names it."""
    await run_reads.begin(w.org, run, X)
    await _read(w.org, f"run:{run}", X, NS, audience="user:p1")
    return {"X-Loom-Run-Id": run}


async def _memory(w: World, token: str, **more: Any) -> bool:
    """Whether `memory.get` serves p1's row of `KEY` to `token`."""
    body = {"namespace": NS, "agent": "a", "user_id": "p1", "memory_key": KEY}
    return bool((await w.ok(token, "memory.get", body | more.pop("body", {}), **more))["found"])


async def _document(w: World, token: str, **body: Any) -> bool:
    """Whether `knowledge.list` lists p1's document `DOC` to `token`."""
    listed = await w.ok(token, "knowledge.list", {"namespace": NS, **body})
    return DOC in {d["source_uri"] for d in listed["rows"]}


def _bounds(monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    """Each read under the id bound, then past it, where every shadow's label sets are
    read in the subquery that applies the rule (`label_scope._admitted_sql`)."""
    yield "under the id bound"
    monkeypatch.setattr(label_scope, "SHADOW_IDS_BOUND_MAX", 0)
    yield "past the id bound"


async def test_a_bots_memory_for_one_person_is_that_persons_row(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    w = world
    body = {"namespace": NS, "agent": "a", "memory_key": KEY, "value": "P1 meets before noon."}
    wrote = await w.ok(w.x, "memory.set", body, **await _run_for_p1(w, "z0"))
    assert (wrote["label_checked"], wrote["input_namespaces"]) == (True, ["user:p1/sa:x"])
    assert await w.rows("loom.memory", "memory_key", KEY) == [
        {"namespace": f"{NS}~derived", "user_id": "p1", "input_namespaces": ["user:p1/sa:x"]}
    ]
    for_p1 = {"X-Loom-On-Behalf-Of": "p1"}
    for bound in _bounds(monkeypatch):
        assert await _memory(w, w.p1), bound
        # A strict caller reads as p1, as a delegation for p1 does.
        assert await _memory(w, w.gateway, **for_p1), bound
        assert await _memory(w, w.gateway, body={"audience": "user:p1"}, **for_p1), bound
        assert not await _memory(w, w.x), bound
        assert not await _memory(w, w.y), bound
        # A person entry is held by whom the request reads as, never by a role.
        assert not await _memory(w, w.admin), bound
        everyone = {"namespace": NS, "agent": "a", "user_id": "*"}
        listed = await w.ok(w.y, "memory.list", everyone)
        assert KEY not in {e["memory_key"] for e in listed["entries"]}, bound
        query = {"namespace": NS, "query": "meets before noon", "read_scope": "namespace"}
        found = await w.ok(w.y, "memory.search", query)
        assert KEY not in {h["memory_key"] for h in found["results"]}, bound


async def test_a_bots_document_for_one_person_is_read_by_that_bot_for_the_person_alone(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    w = world
    body = {"namespace": NS, "source_uri": DOC, "content": "# P1\n\nMeets before noon.\n"}
    wrote = await w.ok(w.x, "knowledge.upsert", body, **await _run_for_p1(w, "z1"))
    assert (wrote["label_checked"], wrote["input_namespaces"]) == (True, ["user:p1/sa:x"])
    assert await w.rows("loom.documents", "source_uri", DOC) == [
        {"namespace": f"{NS}~derived", "user_id": "p1", "input_namespaces": ["user:p1/sa:x"]}
    ]
    for bound in _bounds(monkeypatch):
        assert await _document(w, w.p1), bound
        assert await _document(w, w.x, audience="user:p1"), bound
        assert not await _document(w, w.x), bound  # never under no audience
        assert not await _document(w, w.x, audience="user:p2"), bound
        assert not await _document(w, w.y), bound
        assert not await _document(w, w.y, audience="user:p1"), bound
        assert not await _document(w, w.admin), bound


async def test_a_persons_rows_go_with_a_user_erasure_under_their_handle(world: World) -> None:
    from server.auth.context import set_current_auth
    from server.erasure.api.erasure import ErasureRequestInput
    from server.erasure.app import handlers

    w = world
    await run_reads.begin(w.org, "z2", X)
    # A read for the audience `user:pat` is recorded under the handle it resolved to.
    await _read(w.org, "run:z2", X, NS, audience=f"user:{HANDLE}")
    run = {"X-Loom-Run-Id": "z2"}
    key, doc = "pat_hours", "people/pat.md"
    fact = {"namespace": NS, "agent": "a", "memory_key": key, "value": "Pat meets after lunch."}
    page = {"namespace": NS, "source_uri": doc, "content": "# Pat\n\nMeets after lunch.\n"}
    for op, body in (("memory.set", fact), ("knowledge.upsert", page)):
        wrote = await w.ok(w.x, op, body, **run)
        assert wrote["input_namespaces"] == ["user:pat/sa:x"], op
    stored = [
        *await w.rows("loom.memory", "memory_key", key),
        *await w.rows("loom.documents", "source_uri", doc),
    ]
    assert [r["user_id"] for r in stored] == [HANDLE, HANDLE]
    set_current_auth(None)  # the operator's own call, outside any request of the cases above
    out = await handlers.handle_erasure_request(
        ErasureRequestInput(org=w.org, scope_type="user_id", scope_value=HANDLE, requester="ops")
    )
    assert out.status == "completed", out
    tables = ("loom.memory", "loom.documents", "loom.label_sets")
    assert {t: out.residue.get(t, 0) for t in tables} == dict.fromkeys(tables, 0), out.residue
    assert await w.rows("loom.memory", "memory_key", key) == []
    assert await w.rows("loom.documents", "source_uri", doc) == []


async def test_label_person_writes_is_set_over_http_alone_and_labels_a_persons_write(
    world: World,
) -> None:
    w = world
    await run_reads.begin(w.org, "p0", P1)
    await _read(w.org, "run:p0", P1, "r1")
    run = {"X-Loom-Run-Id": "p0"}
    note = {"namespace": NS, "agent": "a"}
    rota = {**note, "memory_key": "rota", "value": "The rota moves to Mondays."}
    before = await w.ok(w.p1, "memory.set", rota, **run)
    assert (before["label_checked"], before["input_namespaces"]) == (True, [])

    turned = await w.ok(w.admin, "namespace.register", {**REGISTER, "label_person_writes": True})
    assert turned["label_person_writes"] is True and await w.label_person_writes() == 1
    call = {"op": "namespace.register", "arguments": {**REGISTER, "label_person_writes": False}}
    rpc = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": "loom_op", "arguments": call},
    }
    headers = {
        "Authorization": f"Bearer {w.admin}",
        "Mcp-Session-Id": uuid.uuid4().hex,
        "Accept": "application/json, text/event-stream",
    }
    r = await w.http.post("/mcp", json=rpc, headers=headers)
    assert r.status_code == 200, r.text[:400]
    refused = r.json()["result"]
    assert refused.get("isError") is True, refused
    assert refused["structuredContent"]["code"] == "OP_NOT_ON_MCP", refused
    assert await w.label_person_writes() == 1

    rota_next = {**note, "memory_key": "rota_next", "value": "Cover swaps need a day's notice."}
    after = await w.ok(w.p1, "memory.set", rota_next, **run)
    assert after["input_namespaces"] == ["r1"]
    stored = await w.rows("loom.memory", "memory_key", "rota_next")
    assert [r["namespace"] for r in stored] == [f"{NS}~derived"]
    await run_reads._mark_incomplete(_recording(w.org, P1, "run:p0"))
    rota_last = {**note, "memory_key": "rota_last", "value": "Leave goes on the shared sheet."}
    pending = await w.op(w.p1, "memory.set", rota_last, **run)
    assert pending.status_code == 503, pending.text[:400]
    detail = pending.json()["detail"]
    assert (detail["reason"], detail["message"]) == (
        "derivation_pending",
        labels.RUN_INCOMPLETE_TEXT,
    )
    assert await w.rows("loom.memory", "memory_key", "rota_last") == []


async def test_person_read_during_outage_refuses_later_write(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    w = world
    register = {**REGISTER, "label_person_writes": True}
    await w.ok(w.admin, "namespace.register", register)
    await run_reads.begin(w.org, "p9", P1)
    run = {"X-Loom-Run-Id": "p9"}

    async def unavailable(rows: Any) -> None:
        # What the store raises for any failure of its insert.
        raise run_reads.RunReadsUnavailable("ConnectionError")

    read = {"namespace": "r1", "agent": "a", "user_id": "p1", "memory_key": KEY}
    with monkeypatch.context() as m:
        m.setattr(run_reads.store, "insert", unavailable)
        served = await w.op(w.p1, "memory.get", read, **run)
    # A person's read is served though its record was not stored: the run is marked instead.
    assert served.status_code == 200, served.text[:400]
    note = {"namespace": NS, "agent": "a", "memory_key": "after_outage", "value": "Noted."}
    refused = await w.op(w.p1, "memory.set", note, **run)
    assert refused.status_code == 503, refused.text[:400]
    detail = refused.json()["detail"]
    assert (detail["reason"], detail["message"], detail["retryable"]) == (
        "derivation_pending",
        labels.RUN_INCOMPLETE_TEXT,
        False,
    )
    assert await w.rows("loom.memory", "memory_key", "after_outage") == []


async def test_a_personal_agent_that_declares_nothing_is_refused_where_people_are_labelled(
    world: World,
) -> None:
    from server.auth.jwt import mint_token

    w = world
    agent = mint_token(
        "sa:p1-helper", w.org, [NS], ["writer"], ttl_seconds=600, credential_kind="personal_agent"
    )
    body = {"namespace": NS, "agent": "a", "memory_key": "standup", "value": "Standup at nine."}
    # Off by default: a personal agent's write needs no declaration.
    assert (await w.ok(agent, "memory.set", body))["label_checked"] is True
    register = {**REGISTER, "label_person_writes": True}
    await w.ok(w.admin, "namespace.register", register)
    late = {**body, "memory_key": "standup_moved", "value": "Standup moves to ten."}
    refused = await w.op(agent, "memory.set", late)
    assert refused.status_code == 422, refused.text[:400]
    detail = refused.json()["detail"]
    assert (detail["reason"], detail["setting"], detail["namespaces"], detail["message"]) == (
        "derivation_required",
        "label_person_writes",
        [],
        labels.PERSONAL_AGENT_TEXT.format(fields="derived_from, derived_from_run"),
    )
    assert await w.rows("loom.memory", "memory_key", "standup_moved") == []
    # A declaration says what it read: stored, labelled from it.
    wrote = await w.ok(agent, "memory.set", {**late, "labels": []})
    assert (wrote["label_checked"], wrote["input_namespaces"]) == (True, [])


async def test_a_bots_write_audits_the_reads_its_label_leaves_out(world: World) -> None:
    from server.auth.jwt import mint_token

    w = world
    # A token run that read r1, then a run that read the target alone: the run counts.
    token = mint_token("sa:x", w.org, [NS], ["writer"], ttl_seconds=600, jti=X.token_id)
    await _read(w.org, f"tok:{X.token_id}::", X, "r1")
    await run_reads.begin(w.org, "y1", X)
    await _read(w.org, "run:y1", X, NS)
    body = {"namespace": NS, "agent": "a", "memory_key": "rota", "value": "Rota on Mondays."}
    wrote = await w.ok(token, "memory.set", body, **{"X-Loom-Run-Id": "y1"})
    assert (wrote["label_checked"], wrote["input_namespaces"]) == (True, [])
    audited = await w.audited("rota")
    assert (audited["writer_rule"], audited["token_run_excluded"]) == ("bot", ["r1"])
    assert "excluded_reads" not in audited

    # A bot registered to declare builds its label from its declarations alone.
    declares = mint_token(
        "sa:x", w.org, [NS], ["writer"], ttl_seconds=600, bot_flags={"declares_derivation": True}
    )
    await run_reads.begin(w.org, "y2", X)
    await _read(w.org, "run:y2", X, "r1")
    # A text of its own: one that restates `rota` is merged into it, stores nothing and
    # writes no receipt.
    note = {"memory_key": "rota_note", "value": "Leave requests go on the shared sheet."}
    complete = {**body, **note, "labels": [], "derived_from_complete": True}
    wrote = await w.ok(declares, "memory.set", complete, **{"X-Loom-Run-Id": "y2"})
    assert (wrote["label_checked"], wrote["input_namespaces"], wrote["noop"]) == (True, [], False)
    audited = await w.audited("rota_note")
    assert (audited["declaration"], audited["excluded_reads"]) == ("complete", ["r1"])
