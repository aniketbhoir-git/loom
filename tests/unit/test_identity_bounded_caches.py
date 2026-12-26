"""The policy rule cache and the relation-cardinality cache keep one entry per namespace
up to a cap, drop the least recently read one past it, and keep an entry its TTL from
the read's start."""

from __future__ import annotations

import time
from typing import Any

import pytest

from server.identity.app import history_policy as hp
from server.identity.app import namespace_ontology as onto
from server.identity.store import policy as policy_repo
from server.settings import settings


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    now = [1000.0]
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    return now


@pytest.fixture
def rule_reads(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    reads: list[str] = []

    async def list_rules(org: str, namespace: str, ch: Any = None) -> list[dict[str, Any]]:
        reads.append(namespace)
        return []

    monkeypatch.setattr(policy_repo, "list_rules", list_rules)
    return reads


async def test_past_its_cap_the_least_recent_namespaces_rules_read_again(
    rule_reads: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(hp._cache, "_maxsize", 2)
    for ns in ("a", "b", "a", "c", "a", "c"):
        await hp.rules_for("o", ns)
    assert rule_reads == ["a", "b", "c"]
    await hp.rules_for("o", "b")
    assert rule_reads == ["a", "b", "c", "b"]


async def test_rules_are_kept_their_ttl_from_the_reads_start(
    clock: list[float], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "policy_cache_ttl_seconds", 30)

    async def slow(org: str, namespace: str, ch: Any = None) -> list[dict[str, Any]]:
        clock[0] += 10
        return []

    monkeypatch.setattr(policy_repo, "list_rules", slow)
    await hp.rules_for("o", "a")
    clock[0] += 19.9
    assert ("o", "a") in hp._cache
    clock[0] += 0.2
    assert ("o", "a") not in hp._cache


async def test_invalidate_drops_one_namespace_or_every_one(rule_reads: list[str]) -> None:
    for ns in ("a", "b"):
        await hp.rules_for("o", ns)
    hp.invalidate("o", "a")
    assert ("o", "a") not in hp._cache and ("o", "b") in hp._cache
    hp.invalidate()
    assert len(hp._cache) == 0


class _Ontology:
    def __init__(self, clock: list[float] | None = None, seconds: float = 0.0) -> None:
        self.reads: list[str] = []
        self.clock, self.seconds = clock, seconds

    async def query_all(self, sql: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        self.reads.append(params["ns"])
        if self.clock is not None:
            self.clock[0] += self.seconds
        return [
            {
                "kind": "relation_verb",
                "name": "works at",
                "status": "accepted",
                "cardinality": "one",
            }
        ]


class _Down(_Ontology):
    async def query_all(self, sql: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        await super().query_all(sql, params)
        raise RuntimeError("TIMEOUT")


async def test_a_failed_read_declares_no_cardinality_and_is_read_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ch = _Down()
    monkeypatch.setattr("server.core.ch.get_client", lambda: ch)
    assert await onto.load_relation_cardinality("o", "down") == {}
    assert await onto.load_relation_cardinality("o", "down") == {}
    assert ch.reads == ["down", "down"]
    with pytest.raises(RuntimeError):
        await onto.load_snapshot("o", "down")


async def test_past_its_cap_the_least_recent_namespaces_cardinality_reads_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ch = _Ontology()
    monkeypatch.setattr("server.core.ch.get_client", lambda: ch)
    monkeypatch.setattr(onto._ontology_cache, "_maxsize", 2)
    for ns in ("a", "b", "a", "c", "a", "c"):
        await onto.load_relation_cardinality("o", ns)
    assert ch.reads == ["a", "b", "c"]
    await onto.load_relation_cardinality("o", "b")
    assert ch.reads == ["a", "b", "c", "b"]


async def test_a_lowered_cardinality_ttl_reaches_an_entry_already_held(
    clock: list[float], monkeypatch: pytest.MonkeyPatch
) -> None:
    ch = _Ontology()
    monkeypatch.setattr("server.core.ch.get_client", lambda: ch)
    monkeypatch.setattr(settings, "namespace_ontology_cardinality_ttl_s", 60.0)
    await onto.load_relation_cardinality("o", "a")
    monkeypatch.setattr(settings, "namespace_ontology_cardinality_ttl_s", 10.0)
    clock[0] += 11
    await onto.load_relation_cardinality("o", "a")
    assert ch.reads == ["a", "a"]


async def test_cardinality_is_kept_its_ttl_from_the_reads_start(
    clock: list[float], monkeypatch: pytest.MonkeyPatch
) -> None:
    ch = _Ontology(clock, seconds=20.0)
    monkeypatch.setattr("server.core.ch.get_client", lambda: ch)
    monkeypatch.setattr(settings, "namespace_ontology_cardinality_ttl_s", 60.0)
    await onto.load_relation_cardinality("o", "a")
    clock[0] += 39.9
    await onto.load_relation_cardinality("o", "a")
    assert ch.reads == ["a"]
    clock[0] += 0.2
    await onto.load_relation_cardinality("o", "a")
    assert ch.reads == ["a", "a"]


def test_the_ontology_cache_keeps_its_name_and_size() -> None:
    """`LOOM_PROCESS_CACHE_ENTRIES` sizes caches by name: the snapshot of relations and
    entries kept the cardinality cache's."""
    assert onto._ontology_cache.name == "identity.ontology_cardinality"
    assert onto._ontology_cache.maxsize == 50_000
