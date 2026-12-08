"""Proposals are served only when asked, never retire or flag
an established fact, are rejected on failed graded runs only under an
owner-set `auto` policy, and are accepted only by a human administrator
who is not the proposer."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import HTTPException
from pydantic import ValidationError

from server.core.hashing import sha256_value
from server.memory.app import proposals as p
from server.memory.domain import proposal_policy as pp
from server.memory.domain import temporal_sql as ts
from server.observability.audit import digest
from tests.unit.memory_store import heads_from

_HASH = sha256_value("candidate fact")


def test_served_statuses_admit_proposed_only_when_asked() -> None:
    assert "proposed" not in ts.served_statuses()
    assert "proposed" not in ts.served_statuses(include_duplicates=True, include_superseded=True)
    assert ts.served_statuses(include_proposed=True)[-1] == "proposed"
    assert "'proposed'" in ts.served_status_sql(include_proposed=True)
    assert "'proposed'" not in ts.status_predicate()
    assert "'proposed'" in ts.status_predicate(include_proposed=True)


def test_policy_parses_defaults_and_never_turns_auto_on_by_accident() -> None:
    assert pp.parse_policy("") == pp.ProposalPolicy()
    assert pp.parse_policy("{not json").mode == "manual"
    assert (
        pp.parse_policy('{"mode": "auto", "min_passes": 0}').mode == "manual"
    )  # invalid → default
    auto = pp.parse_policy('{"mode": "auto", "min_passes": 3, "reject_after_fails": 2}')
    assert (auto.mode, auto.min_passes, auto.reject_after_fails) == ("auto", 3, 2)
    assert pp.serialize_policy(pp.ProposalPolicy()) == ""
    assert pp.parse_policy(pp.serialize_policy(auto)) == auto


@pytest.mark.parametrize(
    ("passes", "fails", "want"),
    [
        (0, 0, None),
        (1, 0, None),
        (2, 0, "accept"),
        (5, 1, None),
        (2, 2, "reject"),
        (9, 2, "reject"),
    ],
)
def test_policy_verdict_checks_rejection_first(passes: int, fails: int, want: str | None) -> None:
    policy = pp.ProposalPolicy(mode="auto", min_passes=2, max_fails=0, reject_after_fails=2)
    assert p.policy_verdict(policy, p.GradedCounts(passes=passes, fails=fails)) == want


def test_graded_counts_statement_counts_graded_runs_by_relied_on_key() -> None:
    sql = p._GRADED_COUNTS_SQL
    assert "ARRAY JOIN memories_used AS key" in sql
    assert "grade IN ('pass', 'fail')" in sql and "FROM loom.agent_runs FINAL" in sql


def _proposal_row(key: str, status: str, conflict_with: list[str] | None = None) -> Any:
    from tests.unit.test_memory_verify import _row

    return _row(
        memory_key=key,
        status=status,
        conflict_with=conflict_with or [],
        namespace="n",
        agent="a",
        memory_id=f"id-{key}",
        content_sha256=_HASH,
        value="candidate fact",
        version=1,
        actor="process:author",
    )


class _CH:
    async def query_all(self, *args, **kwargs):
        return []

    def __init__(self) -> None:
        self.inserts: list[list[dict[str, Any]]] = []

    async def insert(self, table: str, rows: list[dict[str, Any]], **_: Any) -> None:
        assert table == "loom.memory"
        self.inserts.append(rows)


@pytest.fixture()
def repo(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    from server.auth import aliases, authz, context
    from server.memory import store as memory_repo
    from server.observability import audit

    async def admits(*args: Any, **kwargs: Any) -> bool:
        return True

    async def subjects(*args: Any, **kwargs: Any) -> list[str]:
        return ["t"]

    monkeypatch.setattr(
        context, "current_auth", lambda: SimpleNamespace(subject="t", is_service_account=False)
    )
    monkeypatch.setattr(authz.CachedGate, "admits", admits)
    monkeypatch.setattr(aliases, "read_aliases", subjects)

    rows = {
        "p1": _proposal_row("p1", "proposed"),
        "p2": _proposal_row("p2", "proposed", conflict_with=["id-fact"]),
        "fact": _proposal_row("fact", "active"),
    }
    seen: dict[str, Any] = {
        "mirror": [],
        "audit": [],
        "subjects": [],
        "flagged": [],
        "announced": [],
    }

    async def _many(
        ident: Any, keys: list[str], *, ch: Any = None, strong: bool = False, scope: Any = None
    ) -> list[Any]:
        assert strong and ident.agent == "*"
        return [rows[k] for k in keys if k in rows]

    async def _pending(org: str, namespace: str, keys: list[str], **_: Any) -> list[Any]:
        return [
            {"memory_key": k, "memory_id": rows[k].memory_id, "content_sha256": _HASH}
            for k in keys
            if k in rows and rows[k].status == "proposed"
        ]

    async def _whole(org: str, namespace: str, heads: list[Any], **_: Any) -> dict[str, Any]:
        return {h["memory_id"]: rows[h["memory_key"]] for h in heads}

    async def _heads(keys: Any, **kwargs: Any) -> dict[Any, Any]:
        from server.memory.store.rows import identity_key

        return {identity_key(row): row for row in rows.values() if identity_key(row) in keys}

    monkeypatch.setattr("server.memory.store.write_fence.memory_rows_by_identity_keys", _heads)

    async def _mirror(batch: list[dict[str, Any]], *, ch: Any = None) -> int:
        seen["mirror"].extend(batch)
        return len(batch)

    async def _emit(event_type: str, *, subjects: list[dict[str, Any]], **kw: Any) -> None:
        seen["audit"].extend((event_type, kw["actor"], s["memory_key"]) for s in subjects)
        seen["subjects"].extend(subjects)

    async def _flag(
        org: str, ids: list[str], update: Any, *, ch: Any = None, namespace: str | None = None
    ) -> int:
        seen["flagged"].append((ids, update(_proposal_row("fact", "active"))))
        return len(ids)

    monkeypatch.setattr(memory_repo, "get_many_by_keys", _many)
    monkeypatch.setattr(memory_repo, "pending_heads_by_keys", _pending)
    monkeypatch.setattr(memory_repo, "whole_rows", _whole)
    monkeypatch.setattr(memory_repo, "mirror_status_to_embeddings", _mirror)
    monkeypatch.setattr(memory_repo, "write_versions_by_ids", _flag)

    async def _announce(changes: Any) -> None:
        seen["announced"].extend((event, row["memory_key"]) for event, row in changes)

    monkeypatch.setattr(audit, "emit_many", _emit)
    monkeypatch.setattr(p.webhooks, "announce", _announce)
    seen["rows"] = rows
    return seen


@pytest.mark.parametrize("authenticated", [False, True])
def test_a_proposal_cannot_be_accepted_without_a_human_principal(
    repo: dict[str, Any], monkeypatch: pytest.MonkeyPatch, authenticated: bool
) -> None:
    from server.auth import context

    auth = SimpleNamespace(subject="author", is_service_account=True) if authenticated else None
    monkeypatch.setattr(context, "current_auth", lambda: auth)
    ch = _CH()
    with pytest.raises(HTTPException) as failure:
        asyncio.run(p.decide("o", "n", ["p1"], "accept", actor="process:author", ch=ch))
    assert failure.value.status_code == 403
    assert ch.inserts == []
    assert repo["announced"] == []


def test_a_human_cannot_accept_their_own_proposal(
    repo: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    from server.auth import authz, context

    async def admits(*args: Any, **kwargs: Any) -> bool:
        return True

    monkeypatch.setattr(
        context, "current_auth", lambda: SimpleNamespace(subject="t", is_service_account=False)
    )
    monkeypatch.setattr(authz.CachedGate, "admits", admits)
    repo["rows"]["p1"] = repo["rows"]["p1"].model_copy(update={"actor": "human:t"})
    ch = _CH()
    out = asyncio.run(
        p.decide(
            "o",
            "n",
            ["p1"],
            "accept",
            actor="human:t",
            approved_sha256={"p1": _HASH, "p2": _HASH},
            ch=ch,
        )
    )
    assert out[0].decided is False and out[0].code == "not_independent"
    assert ch.inserts == []


def test_proposal_decisions_require_administrator_access() -> None:
    from server.memory.api.ops_proposals import memory_proposal_decide
    from server.operations.base import Role

    assert memory_proposal_decide.required_role is Role.ADMIN


def test_graded_runs_cannot_automatically_accept_a_proposal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def policy(*args: Any, **kwargs: Any) -> pp.ProposalPolicy:
        return pp.ProposalPolicy(mode="auto", min_passes=2)

    async def proposed(*args: Any, **kwargs: Any) -> list[str]:
        return ["p1"]

    async def counts(*args: Any, **kwargs: Any) -> dict[str, Any]:
        return {"p1": p.GradedCounts(passes=20, fails=0)}

    async def decide(*args: Any, **kwargs: Any) -> list[Any]:
        return [p.DecideResult("p1", True, "active")]

    monkeypatch.setattr(p, "policy_for", policy)
    monkeypatch.setattr(p, "proposal_keys_among", proposed)
    monkeypatch.setattr(p, "graded_counts", counts)
    monkeypatch.setattr(p, "decide", decide)
    assert asyncio.run(p.apply_policy("o", "n", ["p1"], ch=object())) == []


def test_decide_changes_only_proposals_and_mirrors_every_decided_row(repo: dict[str, Any]) -> None:
    ch = _CH()
    out = asyncio.run(
        p.decide(
            "o",
            "n",
            ["p1", "fact", "gone"],
            "accept",
            actor="human:t",
            approved_sha256={"p1": _HASH, "p2": _HASH},
            ch=ch,
        )
    )
    assert [(r.memory_key, r.decided, r.status, r.code) for r in out] == [
        ("p1", True, "active", ""),
        ("fact", False, "active", "not_proposed"),
        ("gone", False, "", "not_found"),
    ]
    assert [r["status"] for r in ch.inserts[0]] == ["active"]
    assert ch.inserts[0][0]["requires_review"] == 0
    assert ch.inserts[0][0]["verified_by"] == "human:t"
    assert ch.inserts[0][0]["verified_sha256"] == _HASH
    # an `active` flip is mirrored too (write_versions_by_ids would skip it)
    assert [r["memory_key"] for r in repo["mirror"]] == ["p1"]
    assert repo["audit"] == [("memory.proposal_accept", "human:t", "p1")]


def test_an_accepted_proposal_that_met_a_contradiction_lands_conflicted(
    repo: dict[str, Any],
) -> None:
    ch = _CH()
    asyncio.run(
        p.decide(
            "o",
            "n",
            ["p2"],
            "accept",
            actor="human:t",
            approved_sha256={"p1": _HASH, "p2": _HASH},
            ch=ch,
        )
    )
    assert ch.inserts[0][0]["status"] == "conflicted"
    ids, update = repo["flagged"][0]
    assert (
        ids == ["id-fact"]
        and update["status"] == "conflicted"
        and "id-p2" in update["conflict_with"]
    )


def test_reject_records_the_reason(repo: dict[str, Any]) -> None:
    ch = _CH()
    asyncio.run(
        p.decide(
            "o",
            "n",
            ["p1"],
            "reject",
            actor="human:t",
            reason="3 fails",
            approved_sha256={"p1": _HASH},
            ch=ch,
        )
    )
    row = ch.inserts[0][0]
    assert (row["status"], row["rejection_reason"]) == ("rejected", "3 fails")


def test_the_reject_audit_row_holds_the_reasons_hash_not_its_text(repo: dict[str, Any]) -> None:
    """The reason is kept on the rejected row, which erasure reaches; the audit row,
    which it does not, keeps its hash and length."""
    reason = "Dana Reyes says the vault code 4417 is wrong"
    asyncio.run(
        p.decide(
            "o",
            "n",
            ["p1"],
            "reject",
            actor="human:t",
            approved_sha256={"p1": _HASH, "p2": _HASH},
            reason=reason,
            ch=_CH(),
        )
    )
    (subject,) = repo["subjects"]
    assert "4417" not in str(subject)
    assert subject["reason"] == digest(reason)
    assert subject["reason"]["chars"] == len(reason)


def test_a_policy_decision_audit_row_records_the_policy(
    repo: dict[str, Any],
) -> None:
    """Loom's own reason is the owner's policy: configuration, kept readable."""
    policy = pp.ProposalPolicy(mode="auto", reject_after_fails=3)
    asyncio.run(
        p.decide(
            "o",
            "n",
            ["p1"],
            "reject",
            actor="process:proposal_policy",
            reason=f"owner policy: {policy.model_dump_json()}",
            policy=policy,
            ch=_CH(),
        )
    )
    (subject,) = repo["subjects"]
    assert subject["policy"] == {
        "mode": "auto",
        "min_passes": 2,
        "max_fails": 0,
        "reject_after_fails": 3,
    }
    assert "reason" not in subject


def test_an_accepted_proposal_is_announced_as_written(repo: dict[str, Any]) -> None:
    """The proposal was never served: accepting it is the key's first served write."""
    asyncio.run(
        p.decide(
            "o",
            "n",
            ["p1", "fact"],
            "accept",
            actor="human:t",
            approved_sha256={"p1": _HASH, "p2": _HASH},
            ch=_CH(),
        )
    )
    assert repo["announced"] == [("memory.written", "p1")]


def test_a_rejected_proposal_is_not_announced(repo: dict[str, Any]) -> None:
    """A rejected proposal was never served or announced: nothing changed for a reader."""
    asyncio.run(
        p.decide(
            "o",
            "n",
            ["p1"],
            "reject",
            actor="human:t",
            approved_sha256={"p1": _HASH, "p2": _HASH},
            ch=_CH(),
        )
    )
    assert repo["announced"] == []


def test_apply_policy_does_nothing_under_manual(monkeypatch: pytest.MonkeyPatch) -> None:
    async def _policy(*a: Any, **k: Any) -> pp.ProposalPolicy:
        return pp.ProposalPolicy()

    async def _boom(*a: Any, **k: Any) -> Any:
        raise AssertionError("manual mode must not read or decide")

    monkeypatch.setattr(p, "policy_for", _policy)
    monkeypatch.setattr(p, "proposal_keys_among", _boom)
    assert asyncio.run(p.apply_policy("o", "n", ["p1"], ch=object())) == []


def test_set_input_takes_proposed_and_the_output_names_the_status() -> None:
    from server.memory.api.models_crud import MemorySetInput, MemorySetOutput

    inp = MemorySetInput(
        org="o", namespace="n", agent="a", memory_key="k", value="v", proposed=True
    )
    assert inp.proposed is True
    assert "status" in MemorySetOutput.model_fields


def test_mark_peers_keeps_a_proposal_on_trial(monkeypatch: pytest.MonkeyPatch) -> None:
    from server.memory import store as memory_repo
    from server.memory.app import conflicts

    writes: list[tuple[list[str], dict[str, Any]]] = []

    async def _write(org: str, ids: list[str], update: Any, *, ch: Any = None, **_: Any) -> int:
        row = (
            _proposal_row("new", "proposed") if ids == ["new"] else _proposal_row("peer", "active")
        )
        writes.append((ids, update(row)))
        return 1

    async def _get(mid: str, **kw: Any) -> Any:
        return _proposal_row(mid, "active")

    monkeypatch.setattr(memory_repo, "write_versions_by_ids", _write)
    monkeypatch.setattr(memory_repo, "get_by_id", _get)
    monkeypatch.setattr(memory_repo, "heads_by_ids", heads_from(_get))
    asyncio.run(
        conflicts.mark_peers_conflicted(
            org="o", namespace="ns", new_memory_id="new", peer_ids=["peer"]
        )
    )
    assert writes == [
        (["new"], {"status": "proposed", "conflict_with": ["peer"]})
    ]  # peers untouched


def test_decide_input_bounds() -> None:
    from server.memory.api.models_proposals import MemoryProposalDecideInput

    with pytest.raises(ValidationError):
        MemoryProposalDecideInput(org="o", namespace="n", memory_keys=[], decision="accept")
    with pytest.raises(ValidationError):
        MemoryProposalDecideInput(org="o", namespace="n", memory_keys=["k"], decision="maybe")  # type: ignore[arg-type]


def test_a_proposal_supersedes_nothing_on_any_refines_path(monkeypatch: pytest.MonkeyPatch) -> None:
    from server.memory import store as memory_repo
    from server.memory.app import conflicts
    from server.memory.domain import conflicts as conflict_rules

    async def _get(mid: str, **kw: Any) -> Any:
        return _proposal_row("new", "proposed")

    async def _never(*a: Any, **k: Any) -> Any:
        raise AssertionError("a proposal must not supersede its peers")

    monkeypatch.setattr(memory_repo, "get_by_id", _get)
    monkeypatch.setattr(memory_repo, "supersede_duplicates", _never)
    peer = conflict_rules.ConflictPeer(
        memory_id="p",
        memory_key="old",
        agent="a",
        user_id="-",
        session_id="-",
        similarity=0.9,
        pinned=False,
        canonical="old",
    )
    n = asyncio.run(
        conflicts.apply_refines(
            org="o",
            namespace="n",
            new_memory_id="new",
            new_memory_key="k",
            refined_peers=[peer],
            ch=object(),
        )
    )
    assert n == 0


def test_acceptance_requires_the_reviewed_content_hash(repo):
    ch = _CH()
    out = asyncio.run(p.decide("o", "n", ["p1"], "accept", actor="human:t", ch=ch))
    assert not out[0].decided and out[0].code == "hash_required"
    assert ch.inserts == []


def test_an_agent_cannot_replace_the_content_after_it_was_reviewed(repo):
    repo["rows"]["p1"] = repo["rows"]["p1"].model_copy(update={"value": "replacement fact"})
    ch = _CH()
    out = asyncio.run(
        p.decide("o", "n", ["p1"], "accept", actor="human:t", approved_sha256={"p1": _HASH}, ch=ch)
    )
    assert not out[0].decided and out[0].code == "changed" and ch.inserts == []


def test_an_unreadable_alias_directory_cannot_establish_an_independent_reviewer(repo, monkeypatch):
    async def unavailable(*args, **kwargs):
        raise TimeoutError("directory unavailable")

    monkeypatch.setattr("server.auth.aliases.read_aliases", unavailable)
    ch = _CH()
    with pytest.raises(TimeoutError):
        asyncio.run(
            p.decide(
                "o", "n", ["p1"], "accept", actor="human:t", approved_sha256={"p1": _HASH}, ch=ch
            )
        )
    assert ch.inserts == []


def test_a_linked_alias_cannot_approve_its_own_proposal(repo, monkeypatch):
    async def linked(*args, **kwargs):
        return ["t", "contact"]

    monkeypatch.setattr("server.auth.aliases.read_aliases", linked)
    repo["rows"]["p1"] = repo["rows"]["p1"].model_copy(update={"actor": "human:CONTACT"})
    ch = _CH()
    out = asyncio.run(
        p.decide("o", "n", ["p1"], "accept", actor="human:t", approved_sha256={"p1": _HASH}, ch=ch)
    )
    assert not out[0].decided and out[0].code == "not_independent" and ch.inserts == []


def test_a_human_administrator_can_accept_what_a_pipeline_proposed(repo):
    """A pipeline's actor names no principal, so every reviewer is independent of it."""
    repo["rows"]["p1"] = repo["rows"]["p1"].model_copy(update={"actor": "process:consolidation"})
    ch = _CH()
    out = asyncio.run(
        p.decide("o", "n", ["p1"], "accept", actor="human:t", approved_sha256={"p1": _HASH}, ch=ch)
    )
    assert out[0].decided and len(ch.inserts) == 1


async def test_listing_decodes_the_native_fixed_string_hash(monkeypatch):
    from server.memory.api.models_proposals import MemoryProposalsInput
    from server.memory.app import proposals_ops

    class CH:
        async def query_all(self, sql, params=None, **kwargs):
            # The locate answers the stored hash; the reads beside it answer nothing.
            if "content_sha256" in sql:
                return [
                    {"memory_key": "p", "mid": "m", "version": 1, "content_sha256": _HASH.encode()}
                ]
            return []

    async def policy(*args, **kwargs):
        return pp.ProposalPolicy()

    monkeypatch.setattr(proposals_ops, "get_client", CH)
    monkeypatch.setattr(p, "policy_for", policy)
    out = await proposals_ops.handle_memory_proposals(MemoryProposalsInput(org="o", namespace="n"))
    assert out.proposals[0].content_sha256 == _HASH


class _CountingCH:
    def __init__(self, n: int = 0) -> None:
        self.n = n
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def query_all(self, sql: str, params: dict[str, Any] | None = None, **_: Any):
        self.calls.append((sql, dict(params or {})))
        return [{"n": self.n}] if "count()" in sql else []


async def test_count_only_answers_every_pending_proposal_past_the_scan_cap(monkeypatch):
    from server.memory.api.models_proposals import MemoryProposalsInput
    from server.memory.app import proposals_ops
    from server.settings import settings

    ch = _CountingCH(n=settings.memory_proposals_scan_cap + 500)

    async def policy(*args, **kwargs):
        return pp.ProposalPolicy()

    monkeypatch.setattr(proposals_ops, "get_client", lambda: ch)
    monkeypatch.setattr(p, "policy_for", policy)
    out = await proposals_ops.handle_memory_proposals(
        MemoryProposalsInput(org="o", namespace="n", count_only=True)
    )
    assert out.total == settings.memory_proposals_scan_cap + 500 and out.proposals == []
    [(sql, _)] = ch.calls
    assert "count()" in sql and "value" not in sql and "LIMIT" not in sql


async def test_count_only_counts_what_the_listing_would_list(monkeypatch):
    from server.memory.api.models_proposals import MemoryProposalsInput
    from server.memory.app import proposals_ops

    ch = _CountingCH()

    async def policy(*args, **kwargs):
        return pp.ProposalPolicy()

    monkeypatch.setattr(proposals_ops, "get_client", lambda: ch)
    monkeypatch.setattr(p, "policy_for", policy)
    narrow = {"org": "o", "namespace": "n", "prefix": "lesson_", "tags": ["deploy"]}
    await proposals_ops.handle_memory_proposals(MemoryProposalsInput(**narrow, count_only=True))
    await proposals_ops.handle_memory_proposals(MemoryProposalsInput(**narrow))
    (count_sql, count_params), (list_sql, list_params) = ch.calls[0], ch.calls[1]

    def where(sql: str) -> str:
        return sql.split("WHERE", 1)[1].split("ORDER BY")[0].strip()

    list_params.pop("cap")
    assert where(count_sql) == where(list_sql) and count_params == list_params
    assert count_params["p"] == "lesson_" and count_params["tags"] == ["deploy"]


# The response model's default policy is manual: a count answers the namespace's own.
async def test_count_only_answers_the_namespace_policy(monkeypatch):
    from server.memory.api.models_proposals import MemoryProposalsInput
    from server.memory.app import proposals_ops

    auto = pp.ProposalPolicy(mode="auto", min_passes=3, reject_after_fails=2)

    async def policy(org, namespace, **kwargs):
        assert (org, namespace) == ("o", "n")
        return auto

    monkeypatch.setattr(proposals_ops, "get_client", lambda: _CountingCH(n=4))
    monkeypatch.setattr(p, "policy_for", policy)
    out = await proposals_ops.handle_memory_proposals(
        MemoryProposalsInput(org="o", namespace="n", count_only=True)
    )
    assert out.model_dump(mode="json") == {
        "proposals": [],
        "total": 4,
        "policy": {"mode": "auto", "min_passes": 3, "max_fails": 0, "reject_after_fails": 2},
    }


async def test_count_only_refuses_a_ready_filter_in_the_handler(monkeypatch):
    from server.core import errors
    from server.memory.api.models_proposals import MemoryProposalsInput
    from server.memory.app import proposals_ops

    def no_client():
        raise AssertionError("the refusal reads nothing")

    monkeypatch.setattr(proposals_ops, "get_client", no_client)
    # The model takes the pair, so the transports run the grant check before this refusal.
    inp = MemoryProposalsInput(org="o", namespace="n", count_only=True, only="ready")
    with pytest.raises(errors.ValidationError, match="count_only"):
        await proposals_ops.handle_memory_proposals(inp)


def test_count_only_with_ready_is_refused_after_the_grant_check_on_both_transports(monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    import server.transport.mcp_call as mcp_call
    from server.operations.registry import OPERATIONS_BY_NAME
    from server.transport import gates
    from server.transport import http as http_mod
    from tests.unit.mcp_probe import serve_probe

    tokens = serve_probe(monkeypatch)["tokens"]
    op = OPERATIONS_BY_NAME["memory.proposals"]
    monkeypatch.setattr(http_mod, "ALL_OPERATIONS", [op])
    app = FastAPI()
    app.include_router(http_mod.build_router())
    http = TestClient(app)

    async def authorize(_op: Any, auth: Any, *_a: Any, **_k: Any) -> None:
        if auth.subject == "intruder":
            raise PermissionError("not a member")

    monkeypatch.setattr(gates, "authorize", authorize)
    body = {"org": "acme", "namespace": "team", "count_only": True, "only": "ready"}
    for who, code in (("intruder", "AUTH_INSUFFICIENT"), ("alice", "VALIDATION_FAILED")):
        r = http.post("/v1/memory.proposals", json=body, headers={"Authorization": f"Bearer {who}"})
        assert r.json()["detail"]["code"] == code, r.text
        params = {"name": op.mcp_tool_name, "arguments": dict(body)}
        out = asyncio.run(mcp_call._call_tool(1, params, auth=tokens[who]))
        assert out["result"]["structuredContent"]["code"] == code, out


async def test_usage_counts_fall_back_when_the_totals_read_fails(monkeypatch):
    """The totals statement raises to its caller; the proposals listing is the caller
    that answers without the counts and says so."""
    from server.memory.app import proposals_ops
    from server.memory.store import usage

    class Down:
        async def query_all(self, sql, params=None, **_):
            raise RuntimeError("usage totals unreadable")

    class Up:
        async def query_all(self, sql, params=None, **_):
            assert "FROM loom.memory_usage_totals" in sql
            assert (params["org"], params["ns"], params["ids"]) == ("o", "n", ["m1"])
            return [{"mid": "m1", "used": 3, "harm": 1}]

    noted: list[tuple[str, str]] = []
    monkeypatch.setattr(
        proposals_ops.degradations, "partial", lambda op, effect, e: noted.append((op, effect))
    )
    with pytest.raises(RuntimeError, match="unreadable"):
        await usage.used_harm_totals("o", "n", ["m1"], ch=Down())
    # Unread, which is not the same answer as no counter.
    assert await proposals_ops._usage_counts(Down(), "o", "n", ["m1"]) is None
    assert noted == [("memory.proposals", "usage_unread")]
    assert await proposals_ops._usage_counts(Up(), "o", "n", ["m1"]) == {"m1": (3, 1)}
    # No id, no statement: a client that fails every read is never asked.
    assert await usage.used_harm_totals("o", "n", [], ch=Down()) == {}
