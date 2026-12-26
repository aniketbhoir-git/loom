"""A search's source filter (`source_filter`): which sources `sources` and `kinds`
select among those the caller reads, where their documents live and the tags that mark
them there, and the one refusal of a name the caller cannot read, which tells no one
whether it exists."""

from __future__ import annotations

import asyncio
import dataclasses
import json
from collections.abc import Sequence
from typing import Any

import pytest

from server.core.errors import BackendUnavailableError, ValidationError, unknown_source
from server.knowledge.app import key_outputs, source_filter
from server.knowledge.app.search import HybridSearchQuery, _filters
from server.knowledge.domain.sources import MIRRORED_ACCESS, KnowledgeSource, home
from server.knowledge.store import source_rules as rules_store
from server.transport.mcp_refusals import refusal_result

ORG = "acme"
READABLE = ["team", "team-acl", "team-closed"]
# The live mirror of each readable namespace that has one.
MIRRORS = {"team-acl": "mirror-1"}


def _source(
    name: str,
    namespace: str = "team",
    *,
    kind: str = "notion",
    access: str = "namespace",
) -> KnowledgeSource:
    return KnowledgeSource(
        org=ORG,
        namespace=namespace,
        name=name,
        kind=kind,
        source_id=f"id-{name}",
        access=access,
        config={"paused": True} if name == "paused-docs" else {},
    )


# Every active source of the deployment, readable or not.
REGISTRY = [
    _source("team-wiki"),
    _source("team-docs", kind="gdrive"),
    _source("team-tickets", kind="linear"),
    _source("paused-docs"),
    _source("restricted-docs", "team-acl", kind="gdrive", access=MIRRORED_ACCESS),
    _source("unhomed-docs", "team-closed", kind="gdrive", access=MIRRORED_ACCESS),
    _source("secret", "finance"),
]

# The key kinds the profiles of two readable sources and of an unreadable one declare.
DECLARED = {
    ("team", "team-wiki"): ["error_code"],
    ("team-acl", "restricted-docs"): ["error_code", "ticket"],
    ("finance", "secret"): ["invoice"],
}


def _stored(monkeypatch: pytest.MonkeyPatch, rows: list[KnowledgeSource]) -> list[tuple[Any, ...]]:
    """`rows` as the store's active sources, read as `selectable_sources_in` and
    `active_names_in` read them: only those of the caller's org and of the namespaces
    asked for, by the names and kinds sent, a mirrored one naming no mirror. Each read is
    recorded with what it was asked for."""
    reads: list[tuple[Any, ...]] = []

    async def selectable(
        org: str, namespaces: Sequence[str], *, names: Sequence[str] = (), kinds: Sequence[str] = ()
    ) -> list[KnowledgeSource]:
        reads.append(("sources", list(names), list(kinds)))
        return [
            s
            for s in rows
            if s.org == org
            and s.namespace in namespaces
            and (not names or s.name in names)
            and (not kinds or s.kind in kinds)
        ]

    async def readable_names(org: str, namespaces: Sequence[str]) -> list[str]:
        reads.append(("names",))
        return sorted({s.name for s in rows if s.org == org and s.namespace in namespaces})

    monkeypatch.setattr(source_filter.store, "selectable_sources_in", selectable)
    monkeypatch.setattr(source_filter.store, "active_names_in", readable_names)
    _declare(monkeypatch, {}, reads)
    return reads


def _declare(
    monkeypatch: pytest.MonkeyPatch,
    declared: dict[tuple[str, str], list[str]],
    reads: list[tuple[Any, ...]] | None = None,
    *,
    ids: dict[tuple[str, str], str] | None = None,
) -> None:
    """`declared` as the key kinds the caller's org's live profile rows declare, by
    (namespace, name), read as `source_rules.declared_key_kinds` reads them: every row of
    the org asked for, readable or not, each with the id of the registry's source of the
    name, or the one `ids` names. Each read is recorded in `reads` with its org."""

    async def rows(org: str) -> list[tuple[Any, ...]]:
        if reads is not None:
            reads.append(("key_kinds", org))
        return [
            (ns, name, (ids or {}).get((ns, name), f"id-{name}"), kinds)
            for (ns, name), kinds in declared.items()
            if org == ORG
        ]

    monkeypatch.setattr(rules_store, "declared_key_kinds", rows)


@pytest.fixture
def registry(monkeypatch: pytest.MonkeyPatch) -> list[KnowledgeSource]:
    """The store's active sources (`_stored`), and the live mirrors of the namespaces
    asked for (`MIRRORS`)."""
    rows = list(REGISTRY)

    async def live(org: str, namespaces: list[str]) -> dict[str, str]:
        assert org == ORG
        return {ns: MIRRORS[ns] for ns in namespaces if ns in MIRRORS}

    _stored(monkeypatch, rows)
    monkeypatch.setattr(source_filter.mirrors, "live_mirrors", live)
    return rows


def _resolve(sources: Sequence[str] = (), kinds: Sequence[str] = (), **more: Any) -> Any:
    return asyncio.run(source_filter.resolve(ORG, READABLE, sources=sources, kinds=kinds, **more))


def _refusal(sources: list[str]) -> ValidationError:
    with pytest.raises(ValidationError) as refused:
        _resolve(sources)
    return refused.value


def test_an_unreadable_name_and_a_missing_one_get_the_same_bytes(
    registry: list[KnowledgeSource],
) -> None:
    """Fails when the refusal of a source that sits where the caller cannot read differs
    in any byte from that of a name no source has, or suggests an unreadable name."""
    there = json.dumps(_refusal(["secret"]).to_detail(), sort_keys=True)
    registry[:] = [s for s in registry if s.name != "secret"]
    nowhere = json.dumps(_refusal(["secret"]).to_detail(), sort_keys=True)
    assert there == nowhere
    detail = json.loads(there)
    assert (detail["reason"], detail["field"], detail["index"]) == ("unknown_source", "sources", 0)
    assert "secret" not in detail["nearest"] and "secret" not in detail["message"]


def test_the_refusal_suggests_readable_names_close_to_the_one_sent(
    registry: list[KnowledgeSource],
) -> None:
    """Fails when the suggestions hold an unreadable name or more than five, the message
    does not list them, names the entry sent, or the entry's place is not named."""
    refused = _refusal(["team-wiki", "team-wikki"])
    detail = refused.to_detail()
    assert detail["index"] == 1
    assert detail["nearest"][0] == "team-wiki" and len(detail["nearest"]) <= 5
    assert set(detail["nearest"]) <= {s.name for s in REGISTRY if s.namespace in READABLE}
    assert "Readable sources close to it: team-wiki" in refused.message
    assert "team-wikki" not in refused.message
    far = _refusal(["zzzzzzzz"])
    assert far.to_detail()["nearest"] == []
    assert "No readable source name is close to it" in far.message


def test_another_orgs_source_in_a_namespace_of_the_same_name_is_unknown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Another org registers `partner-wiki` on its own `team` namespace. Fails when the
    registry is read for any org but the caller's, so that source is selected by its name
    or its kind, or named among the suggestions."""
    _stored(
        monkeypatch,
        [_source("team-wiki"), dataclasses.replace(_source("partner-wiki"), org="globex")],
    )
    refused = _refusal(["partner-wiki"])
    detail = refused.to_detail()
    assert (detail["reason"], detail["index"]) == ("unknown_source", 0)
    assert "partner-wiki" not in detail["nearest"] and "partner-wiki" not in refused.message
    assert [s.name for s in _resolve(kinds=["notion"]).sources] == ["team-wiki"]


def test_a_model_that_reads_only_the_tool_text_sees_the_suggestions() -> None:
    """Fails when the MCP refusal's text, which a host shows the model, leaves out the
    readable names the refusal suggests."""
    text = refusal_result(unknown_source("sources", 0, ["team-wiki", "team-docs"]))["content"][0][
        "text"
    ]
    assert "team-wiki" in text and "team-docs" in text


def test_sources_and_kinds_both_hold(registry: list[KnowledgeSource]) -> None:
    """Fails when a source must satisfy only one of `sources` and `kinds`, an unknown kind
    is refused, or a paused source is not selected."""
    both = _resolve(["team-wiki", "team-docs"], ["gdrive"])
    assert [s.name for s in both.sources] == ["team-docs"]
    by_kind = _resolve(kinds=["notion"])
    assert {s.name for s in by_kind.sources} == {"team-wiki", "paused-docs"}
    none = _resolve(kinds=["calendar"])
    assert none.sources == () and none.homes == () and none.namespaces == frozenset()
    assert _resolve() is None


def test_a_filter_reads_only_the_sources_it_names(
    monkeypatch: pytest.MonkeyPatch, registry: list[KnowledgeSource]
) -> None:
    """Fails when a filter reads every source of the namespaces the caller reads, not
    those its names select, or with no name those of its kinds; when a name of another
    kind is refused as unknown; or when the readable names are read but to rank a
    refusal's suggestions."""
    reads = _stored(monkeypatch, registry)
    both = _resolve(["team-wiki", "team-docs"], ["gdrive"])
    assert [s.name for s in both.sources] == ["team-docs"]
    by_kind = {s.name for s in _resolve(kinds=["gdrive"]).sources}
    assert by_kind == {"team-docs", "restricted-docs", "unhomed-docs"}
    assert reads == [("sources", ["team-wiki", "team-docs"], []), ("sources", [], ["gdrive"])]
    reads.clear()
    _refusal(["team-wikki"])
    assert reads == [("sources", ["team-wikki"], []), ("names",)]


def test_the_homes_mark_a_sources_documents_where_they_live(
    registry: list[KnowledgeSource],
) -> None:
    """Fails when the selection's homes are not `sources.home`'s (a namespace source's
    name tag in its namespace, a mirrored source's id tag in its namespace's live mirror,
    which its registry row does not name), keep a mirrored source in a namespace with no
    live mirror, or the selection does not name the namespaces the sources sit in."""
    chosen = _resolve(["team-wiki", "restricted-docs", "unhomed-docs"])
    wiki, restricted = chosen.sources[0], chosen.sources[1]
    assert (wiki.name, restricted.name, restricted.mirror) == (
        "team-wiki",
        "restricted-docs",
        "mirror-1",
    )
    assert chosen.homes == tuple(sorted([home(wiki), home(restricted)]))
    assert chosen.homes == (
        ("mirror-1", "source-id:id-restricted-docs"),
        ("team", "source:team-wiki"),
    )
    assert chosen.namespaces == frozenset({"team", "team-acl", "team-closed"})


def test_one_read_of_the_sources_selects_for_several_filters_as_resolve_does(
    monkeypatch: pytest.MonkeyPatch, registry: list[KnowledgeSource]
) -> None:
    """Fails when `selectable` reads by name or kind, leaves a mirrored source unhomed, or
    when `select` keeps other sources or key kinds than `resolve` keeps, a document set's
    key kind among them, or refuses a name with other bytes or suggestions."""
    reads = _stored(monkeypatch, registry)
    _declare(monkeypatch, DECLARED)
    found = asyncio.run(source_filter.selectable(ORG, READABLE))
    assert reads == [("sources", [], [])]
    declared = asyncio.run(key_outputs.declared_key_kinds(ORG, found))
    for names, kinds in (
        (["team-wiki", "team-docs"], ["error_code"]),
        ([], ["gdrive", "error_code"]),
        (["team-wiki", "team-docs"], ["gdrive"]),
        ([], ["gdrive"]),
    ):
        picked = source_filter.select(found, sources=names, kinds=kinds, declared=declared)
        assert picked == _resolve(names, kinds)
    assert source_filter.select(found, sources=[], kinds=["error_code"]).sources == ()
    assert ("mirror-1", "source-id:id-restricted-docs") in picked.homes
    with pytest.raises(ValidationError) as refused:
        source_filter.select(found, sources=["team-wikki"], kinds=[])
    assert refused.value.to_detail() == _refusal(["team-wikki"]).to_detail()


def test_a_source_name_keeps_documents_only_in_its_own_namespace(
    registry: list[KnowledgeSource],
) -> None:
    """Two namespaces each register a source named `notes`, a Notion one in one and a
    drive in the other. Fails when a filter on the Notion kind, which also selects a
    source of the drive's namespace, keeps the drive's documents: the term binds each tag
    to its namespace, and leaves the tags alone first for the bloom index."""
    registry[:] = [
        _source("notes", "team"),
        _source("notes", "team-acl", kind="gdrive"),
        _source("handbook", "team-acl"),
    ]
    chosen = _resolve(kinds=["notion"])
    assert chosen.homes == (("team", "source:notes"), ("team-acl", "source:handbook"))
    where, params = _filters(
        HybridSearchQuery(
            org=ORG,
            namespaces=tuple(READABLE),
            embedding_model="m",
            query_vec=[],
            top_k=5,
            source_homes=chosen.homes,
        )
    )
    [term] = [w for w in where if "src_homes" in w]
    assert term.startswith("hasAny(tags, {src_tags:Array(String)}) AND ")
    assert "arrayMap(t -> (namespace, t), tags)" in term
    assert params["src_tags"] == ["source:handbook", "source:notes"]
    # The drive in `team-acl` carries `source:notes`, a tag the filter names, but not in
    # its namespace: no pair keeps it.
    assert ("team-acl", "source:notes") not in params["src_homes"]


def test_a_later_page_selects_what_is_left_of_its_sources(
    registry: list[KnowledgeSource],
) -> None:
    """Fails when a page of a listing whose source was removed since its first page is
    refused, so its parked hits are lost, or the removed name selects anything."""
    registry[:] = [s for s in registry if s.name != "team-docs"]
    left = _resolve(["team-wiki", "team-docs"], refuse=False)
    assert [s.name for s in left.sources] == ["team-wiki"]
    assert _resolve(["team-docs"], refuse=False).homes == ()
    _refusal(["team-docs"])


def test_a_key_kind_keeps_the_sources_that_declare_it(
    monkeypatch: pytest.MonkeyPatch, registry: list[KnowledgeSource]
) -> None:
    """Fails when a key kind is read as a source kind, so it selects nothing, keeps a
    source that does not declare it, or is not named for the legs once; when a source kind
    sent beside it does not narrow the sources too; or when a name it does not hold is
    kept."""
    _declare(monkeypatch, DECLARED)
    chosen = _resolve(kinds=["error_code"])
    assert [s.name for s in chosen.sources] == ["team-wiki", "restricted-docs"]
    assert chosen.key_kinds == ("error_code",)
    assert _resolve(kinds=["error_code", "error_code"]).key_kinds == ("error_code",)
    both = _resolve(kinds=["gdrive", "error_code"])
    assert ([s.name for s in both.sources], both.key_kinds) == (
        ["restricted-docs"],
        ("error_code",),
    )
    named = _resolve(["team-wiki", "team-docs"], ["error_code"])
    assert ([s.name for s in named.sources], named.key_kinds) == (["team-wiki"], ("error_code",))
    # No named source declares it, so it is a kind none of them has.
    none = _resolve(["team-wiki", "team-docs"], ["ticket"])
    assert (none.sources, none.key_kinds) == ((), ())
    assert chosen.within(["team"]).key_kinds == ("error_code",)


def test_source_kinds_alone_read_no_profile(
    monkeypatch: pytest.MonkeyPatch, registry: list[KnowledgeSource]
) -> None:
    """Fails when a filter of the kinds a source row carries alone reads the profiles,
    which a key kind may not be named after, or a kind that may be a key kind is judged
    without the org's declarations, read once."""
    reads = _stored(monkeypatch, registry)
    _declare(monkeypatch, DECLARED, reads)
    assert _resolve(kinds=["gdrive", "notion", "mcp"]).key_kinds == ()
    assert reads == [("sources", [], ["gdrive", "notion", "mcp"])]
    reads.clear()
    _resolve(kinds=["error_code"])
    assert reads == [("sources", [], []), ("key_kinds", ORG)]


def test_the_worker_kind_is_a_source_kind_beside_any_key_kind(
    monkeypatch: pytest.MonkeyPatch, registry: list[KnowledgeSource]
) -> None:
    """A worker's source carries the kind `mcp`, and a profile declares other key kinds,
    one of them stored as `mcp`. Fails when `kinds: ["mcp"]` reads the profiles or keeps
    anything but the worker's sources, or when `mcp` sent beside a key kind is read as a
    key kind, which would drop the worker's documents and keep only chunks holding
    `mcp:<term>`."""
    registry.append(_source("worker-docs", kind="mcp"))
    reads = _stored(monkeypatch, registry)
    declared = {
        **DECLARED,
        ("team", "team-wiki"): ["error_code", "mcp"],
        ("team", "worker-docs"): ["error_code"],
    }
    _declare(monkeypatch, declared, reads)
    alone = _resolve(kinds=["mcp"])
    assert ([s.name for s in alone.sources], alone.key_kinds) == (["worker-docs"], ())
    assert reads == [("sources", [], ["mcp"])]
    both = _resolve(kinds=["mcp", "error_code"])
    assert ([s.name for s in both.sources], both.key_kinds) == (["worker-docs"], ("error_code",))


def test_key_kind_of_an_unreadable_source_selects_nothing(
    monkeypatch: pytest.MonkeyPatch, registry: list[KnowledgeSource]
) -> None:
    """`invoice` is declared only in a namespace the caller cannot read. Fails when it
    selects anything, is refused, or answers otherwise than a kind no source has, which
    would tell the caller it exists; or when the org's declarations, read once, answer
    that source's for the sources the caller reads."""
    reads = _stored(monkeypatch, registry)
    _declare(monkeypatch, DECLARED, reads)
    hidden, unknown = _resolve(kinds=["invoice"]), _resolve(kinds=["no_such_kind"])
    assert hidden == unknown
    assert (hidden.sources, hidden.homes, hidden.key_kinds) == ((), (), ())
    readable = [s for s in registry if s.namespace in READABLE]
    answered = asyncio.run(key_outputs.declared_key_kinds(ORG, readable))
    assert answered.keys() == {("team", "team-wiki"), ("team-acl", "restricted-docs")}
    assert reads.count(("key_kinds", ORG)) == 1


def test_a_profile_row_another_source_id_wrote_declares_nothing(
    monkeypatch: pytest.MonkeyPatch, registry: list[KnowledgeSource]
) -> None:
    """A retired source of the name left its profile row. Fails when the source
    registered under the name now is kept for the key kind that row declares."""
    _declare(monkeypatch, DECLARED, ids={("team", "team-wiki"): "id-retired"})
    assert [s.name for s in _resolve(kinds=["error_code"]).sources] == ["restricted-docs"]


def test_declared_key_kinds_is_cached(
    monkeypatch: pytest.MonkeyPatch, registry: list[KnowledgeSource]
) -> None:
    """Fails when two searches with a key kind read the profiles twice within the cache's
    life, even for callers that read other namespaces, a profile apply on this replica
    (`forget_declared`) does not make the next one read them again, one of another org
    drops the entry, or a failed read is kept."""
    reads: list[tuple[Any, ...]] = []
    _declare(monkeypatch, DECLARED, reads)
    for _ in range(2):
        assert _resolve(kinds=["error_code"]).key_kinds == ("error_code",)
    narrower = asyncio.run(source_filter.resolve(ORG, ["team"], sources=[], kinds=["error_code"]))
    assert [s.name for s in narrower.sources] == ["team-wiki"]
    key_outputs.forget_declared("globex")
    _resolve(kinds=["error_code"])
    assert len(reads) == 1
    key_outputs.forget_declared(ORG)
    _resolve(kinds=["error_code"])
    assert len(reads) == 2
    key_outputs.forget_declared(ORG)

    async def down(org: str) -> list[tuple[Any, ...]]:
        raise BackendUnavailableError("clickhouse unavailable")

    monkeypatch.setattr(rules_store, "declared_key_kinds", down)
    with pytest.raises(BackendUnavailableError):
        _resolve(kinds=["error_code"])
    _declare(monkeypatch, DECLARED, reads)
    assert _resolve(kinds=["error_code"]).key_kinds == ("error_code",)
    assert len(reads) == 3


def test_the_kind_keys_are_a_term_of_every_leg_under_their_own_name() -> None:
    """Fails when the kind keys are not a term on the chunks' keys, which the keys bloom
    index prunes by, or are bound as `query_keys`, the exact-key leg's parameter."""
    where, params = _filters(
        HybridSearchQuery(
            org=ORG,
            namespaces=tuple(READABLE),
            embedding_model="m",
            query_vec=[],
            top_k=5,
            kind_keys=("error_code:62",),
        )
    )
    assert "hasAny(keys, {kind_keys:Array(String)})" in where
    assert params["kind_keys"] == ["error_code:62"] and "query_keys" not in params
