"""A source extractor's key outputs on the write path: the sync's write of an item keys its
chunks with the item's source profile before it takes the source's claim, a write that
is not the sync's keys nothing unless the stored row keeps the sync as its author, a
head that moves before the claim and gives or takes that author refuses the write, a
failed profile read fails the write, the bulk path keys each entry, keys stay out of the
embedding input, the write hands its `keys` digest to the derive, a hidden passage gives
no key and a match across a cut one keys as the text a read serves reads it, a stored
row's `document_keys` are the key outputs' keys its write stored (none for an ingested
file), and a recheck that cuts a synced text again keys its chunks again. A defect these
fail on: keys on a pushed write, a sync write that stores unkeyed chunks when the
profile is unreadable, a rewrite of a synced item's unchanged text by another writer
that drops its keys, chunks keyed for an author the row no longer keeps, a key in a
hidden passage, a key the stored text gives before a cut passage, a value hidden first
that keys no chunk where it shows, a
vector embedded again for a change of keys alone, a long text matched on the event loop,
and a key range check that does not read the stored highest number the derive's reads,
or reads one only a link output checks."""

from __future__ import annotations

import asyncio
import json
import threading
import uuid
from collections.abc import Callable, Sequence
from datetime import datetime
from typing import Any

import pytest

from server.cli.ops import _rewrite_body
from server.core.errors import BackendUnavailableError, ValidationError
from server.knowledge.api.models_knowledge import KnowledgeAddInput, KnowledgeBulkAddInput
from server.knowledge.app import (
    document_effects,
    ingest_run,
    item_links_write,
    key_outputs,
    screening,
    source_profile,
    source_sync,
)
from server.knowledge.app import writes as kh
from server.knowledge.app.document_effects import WriteContext
from server.knowledge.domain import hidden_text, reference_rules
from server.knowledge.domain.chunking import Chunk
from server.knowledge.domain.item_links import ItemRef
from server.knowledge.domain.source_profile import (
    KEYS_CLASS,
    ProfileUnreadable,
    SourceProfile,
    StoredProfile,
    class_digests,
)
from server.knowledge.domain.sources import SYNC_WORKER_ACTOR, json_object
from server.knowledge.store import held_items
from server.knowledge.store.documents import DocumentRow
from server.knowledge.store.pg_documents import HeadMoved
from server.memory.domain.provenance import pipeline_actor
from server.settings import settings
from tests.unit.source_claims_fake import claims as claims  # the fixture
from tests.unit.test_document_row_builder import _FakeEmbedder
from tests.unit.test_knowledge_writes import _source, _Store

ERROR_KEYS: dict[str, Any] = {
    "id": "error_codes",
    "pattern": r"\berror (?P<code>[0-9]{1,4})\b",
    "address": {"template": "https://errors.example.com/{code}", "context": "none"},
    "output": [{"type": "key", "kind": "error_code", "capture": "code"}],
}
KEYED = SourceProfile.model_validate({"extractors": [ERROR_KEYS]})
TICKETS: dict[str, Any] = {
    "id": "ticket_refs",
    "pattern": r"\b(?P<project>[A-Z]{2,5})-(?P<number>[0-9]{1,6})\b",
    "address": {"template": "https://tracker.example.com/{project}/{number}", "context": "none"},
    "output": [{"type": "link", "relation": "references"}],
}
# several chunks of text within the characters a deployment's rules read of an item
# (`extraction.DEPLOYMENT_SCAN_CHARS`), so every match in it is read
FILLER = " ".join(f"word{n}" for n in range(800))
# a cloud access key id the secret screen finds
CLOUD = "AKIA" + "Q7" * 8


def _governed(
    monkeypatch: pytest.MonkeyPatch, profile: SourceProfile = KEYED, reads: list[str] | None = None
) -> None:
    """Every item the profile reader is asked for is governed by `profile`."""

    async def for_item(
        org: str, namespace: str, source_uri: str, tags: Sequence[str]
    ) -> tuple[ItemRef, StoredProfile]:
        if reads is not None:
            reads.append(source_uri)
        return ItemRef(org, namespace, source_uri, 0, "decks", namespace), StoredProfile(profile, 1)

    monkeypatch.setattr(source_profile, "for_item", for_item)


def _sync_write(
    monkeypatch: pytest.MonkeyPatch,
    content: str,
    store: _Store | None = None,
    hidden: hidden_text.HiddenMarks | None = None,
) -> _Store:
    store = store or _Store(monkeypatch)

    async def free(_src: Any, _uri: str) -> bool:
        return True

    monkeypatch.setattr(source_sync, "_may_write", free)
    item = {"id": "file-1", "name": "Plan"}
    with pipeline_actor(SYNC_WORKER_ACTOR):
        wrote = asyncio.run(
            source_sync.write_document(
                _source(), item, "doc-a", content, ingested_format="", hidden=hidden
            )
        )
    assert wrote
    return store


def _keys(store: _Store) -> list[list[str]]:
    return [list(c["keys"]) for c in store.chunks]


async def _keyed(
    content: str, *, uri: str = "doc-a", namespace: str = "n", title: str = "Plan"
) -> key_outputs.Keyed:
    """One chunk of a sync write of `content`, keyed under the item's profile."""
    tags = ["source:decks"]
    profile = await key_outputs.key_profile(
        "o", namespace, actor=SYNC_WORKER_ACTOR, source_uri=uri, tags=tags
    )
    return await key_outputs.keyed(
        profile,
        tags=tags,
        title=title,
        content=content,
        metadata={},
        chunks=[Chunk(idx=0, text=content)],
        spans=(),
    )


def test_sync_write_stores_kind_keys_on_chunks(monkeypatch: pytest.MonkeyPatch) -> None:
    _governed(monkeypatch)
    content = f"The deploy failed with error 62.\n\n{FILLER}\n\nThen error 7 and error 62 again."
    store = _sync_write(monkeypatch, content)
    assert len(store.chunks) > 1
    first, *_, last = store.chunks
    assert "error 62" in first["content"] and first["keys"] == ["error_code:62"]
    # a repeated reference is one match: its key goes to the chunk it first appears in
    assert "error 7" in last["content"] and last["keys"] == ["error_code:7"]
    assert all(c["keys"] == [] for c in store.chunks[1:-1])


def test_pushed_write_stores_no_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    reads: list[str] = []
    _governed(monkeypatch, reads=reads)
    store = _Store(monkeypatch)
    body = KnowledgeAddInput(
        org="o", namespace="n", source_uri="doc-a", content="error 62", tags=["source:decks"]
    )
    asyncio.run(kh.handle_knowledge_add(body))
    assert _keys(store) == [[]] and reads == []


def test_profile_read_error_fails_the_write(monkeypatch: pytest.MonkeyPatch) -> None:
    async def unread(*_: Any, **__: Any) -> Any:
        raise BackendUnavailableError("profile unread")

    monkeypatch.setattr(source_profile, "for_item", unread)
    store = _Store(monkeypatch)
    with pytest.raises(BackendUnavailableError):
        _sync_write(monkeypatch, "error 62", store)
    assert store.documents == [] and store.chunks == []


def test_a_profile_without_key_outputs_keys_nothing_and_stamps_an_empty_digest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _governed(monkeypatch, SourceProfile.model_validate({"extractors": [TICKETS]}))
    seen = _contexts(monkeypatch)
    store = _sync_write(monkeypatch, "error 62 in ENG-12")
    assert _keys(store) == [[]] and [c.keys_digest for c in seen] == [""]


def test_bulk_path_keys_its_entries(monkeypatch: pytest.MonkeyPatch) -> None:
    _governed(monkeypatch)
    store = _Store(monkeypatch)
    entries = [
        {"source_uri": "doc-a", "content": "error 62", "tags": ["source:decks"]},
        {"source_uri": "doc-b", "content": "error 7", "tags": ["source:decks"]},
    ]
    with pipeline_actor(SYNC_WORKER_ACTOR):
        asyncio.run(
            kh.handle_knowledge_bulk_add(
                KnowledgeBulkAddInput(org="o", namespace="n", entries=entries)
            )
        )
    assert {c["source_uri"]: c["keys"] for c in store.chunks} == {
        "doc-a": ["error_code:62"],
        "doc-b": ["error_code:7"],
    }


def test_bulk_path_reads_a_sources_profile_once_for_its_entries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fails when a bulk add reads the profile of one source again for each of its
    entries outside a sync pass."""
    reads: list[list[str]] = []

    async def item_source(org: str, ns: str, uri: str, tags: Sequence[str]) -> Any:
        return item_links_write.NamedItem(ItemRef(org, ns, uri, 0, "decks", ns), (ns, "decks"), "")

    async def profile_rows(org: str, ns: str, names: Sequence[str]) -> dict[str, list[Any]]:
        reads.append(list(names))
        return {n: [] for n in names}

    monkeypatch.setattr(item_links_write, "item_source", item_source)
    monkeypatch.setattr(source_profile, "read_profile_rows", profile_rows)
    _Store(monkeypatch)
    entries = [
        {"source_uri": "doc-a", "content": "error 62", "tags": ["source:decks"]},
        {"source_uri": "doc-b", "content": "error 7", "tags": ["source:decks"]},
    ]
    with pipeline_actor(SYNC_WORKER_ACTOR):
        asyncio.run(
            kh.handle_knowledge_bulk_add(
                KnowledgeBulkAddInput(org="o", namespace="n", entries=entries)
            )
        )
    assert reads == [["decks"]]


def test_bulk_path_reads_a_mirrored_sources_registration_once_for_its_entries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fails when a bulk add reads the registration of one mirrored source (its mirror's
    owner and the active registrations there) again for each of its entries outside a
    sync pass, beside its profile."""
    sid = str(uuid.UUID(int=7))
    owners: list[list[str]] = []
    registrations: list[list[str]] = []
    reads: list[tuple[str, list[str]]] = []

    async def mirror_owners(org: str, namespaces: Sequence[str]) -> dict[str, str]:
        owners.append(list(namespaces))
        return {ns: "home" for ns in namespaces}

    async def active_sources(org: str, namespaces: Sequence[str]) -> list[dict[str, Any]]:
        registrations.append(list(namespaces))
        return [{"source_id": sid, "namespace": "home", "name": "decks"}]

    async def profile_rows(org: str, ns: str, names: Sequence[str]) -> dict[str, list[Any]]:
        reads.append((ns, list(names)))
        return {n: [] for n in names}

    monkeypatch.setattr(item_links_write.legal_holds, "mirror_owners", mirror_owners)
    monkeypatch.setattr(item_links_write.source_access, "active_sources", active_sources)
    monkeypatch.setattr(source_profile, "read_profile_rows", profile_rows)
    _Store(monkeypatch)
    tags = ["source:decks", f"source-id:{sid}"]
    entries = [
        {"source_uri": f"doc-{name}#{sid}", "content": "error 62", "tags": tags}
        for name in ("a", "b")
    ]
    with pipeline_actor(SYNC_WORKER_ACTOR):
        asyncio.run(
            kh.handle_knowledge_bulk_add(
                KnowledgeBulkAddInput(org="o", namespace="n", entries=entries)
            )
        )
    assert owners == [["n"]] and registrations == [["home"]]
    assert reads == [("home", ["decks"])]


def test_keys_leave_the_embed_input_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    content = "The deploy failed with error 62."
    _governed(monkeypatch)
    keyed = _sync_write(monkeypatch, content).chunks
    _governed(monkeypatch, SourceProfile.model_validate({}))
    plain = _sync_write(monkeypatch, content).chunks
    assert [c["keys"] for c in keyed] == [["error_code:62"]] and plain[0]["keys"] == []
    assert [c["embed_input_sha256"] for c in keyed] == [c["embed_input_sha256"] for c in plain]


def _contexts(monkeypatch: pytest.MonkeyPatch) -> list[WriteContext]:
    """The contexts every write's effects run on, a single write's and a bulk path's."""
    seen: list[WriteContext] = []
    real = document_effects.after_publish_many

    async def spy(ctxs: Sequence[WriteContext]) -> Any:
        seen.extend(ctxs)
        return await real(ctxs)

    monkeypatch.setattr(document_effects, "after_publish_many", spy)
    return seen


def test_sync_write_stamps_the_keys_digest(monkeypatch: pytest.MonkeyPatch) -> None:
    _governed(monkeypatch)
    seen = _contexts(monkeypatch)
    _sync_write(monkeypatch, "error 62")
    (ctx,) = seen
    assert ctx.keys_digest == class_digests(KEYED, (KEYS_CLASS,))[KEYS_CLASS] != ""


def _rechunked(row: DocumentRow) -> None:
    """`loom rechunk`'s write of the stored row's own text, as the operator (its
    source's screen left out)."""
    body = _rewrite_body(row)
    asyncio.run(
        kh.handle_knowledge_upsert(
            body, read_version=row.version, review_route="internal:rechunk", embed_path="rechunk"
        )
    )


def _added_again(row: DocumentRow) -> None:
    """A writer's bulk add of the stored row's own text."""
    entry: dict[str, Any] = {
        "source_uri": row.source_uri,
        "content": row.content,
        "title": row.title,
        "tags": list(row.tags),
        "metadata": json_object(row.metadata),
    }
    asyncio.run(
        kh.handle_knowledge_bulk_add(
            KnowledgeBulkAddInput(org=row.org, namespace=row.namespace, entries=[entry])
        )
    )


@pytest.mark.parametrize("rewrite", [_rechunked, _added_again], ids=["rechunk", "bulk_add"])
def test_another_writers_rewrite_of_a_synced_text_keys_it_as_the_syncs(
    monkeypatch: pytest.MonkeyPatch, rewrite: Callable[[DocumentRow], None]
) -> None:
    """Sending a synced item's unchanged text again keeps the sync as its author, whom
    the derive reads, so the write keys the new chunks under the item's profile and
    hands the derive its digest; a defect: unkeyed chunks under an empty digest, which
    drop the item's keys until its text changes upstream."""
    _governed(monkeypatch)
    store = _sync_write(monkeypatch, "Failed with error 62.")
    seen = _contexts(monkeypatch)
    rewrite(DocumentRow(**store.documents[-1]))
    row = store.documents[-1]
    assert (row["revision"], row["actor"]) == (2, SYNC_WORKER_ACTOR)
    new = [c["keys"] for c in store.chunks if c["doc_version"] == row["version"]]
    assert new == [["error_code:62"]]
    assert [c.keys_digest for c in seen] == [_keys_digest(KEYED)]


def _synced_meanwhile(monkeypatch: pytest.MonkeyPatch, store: _Store, content: str) -> None:
    """The sync writes `content` to the item after another writer's write keyed its
    chunks and before that write takes the source's claim: the head moves under it."""
    real = kh._keyed

    async def then_synced(*args: Any) -> key_outputs.Keyed:
        keyed = await real(*args)
        head = store.documents[-1]
        moved = {"version": head["version"] + 1, "revision": head["revision"] + 1}
        store.documents.append({**head, **moved, "content": content})
        return keyed

    monkeypatch.setattr(kh, "_keyed", then_synced)


def _written(row: DocumentRow, content: str, *, bulk: bool) -> None:
    """A writer's add of `content` to the stored row's item, as one write or a bulk one."""
    entry: dict[str, Any] = {
        "source_uri": row.source_uri,
        "content": content,
        "tags": list(row.tags),
        "metadata": json_object(row.metadata),
    }
    org, ns = row.org, row.namespace
    write = (
        kh.handle_knowledge_bulk_add(KnowledgeBulkAddInput(org=org, namespace=ns, entries=[entry]))
        if bulk
        else kh.handle_knowledge_add(KnowledgeAddInput(org=org, namespace=ns, **entry))
    )
    asyncio.run(write)


@pytest.mark.parametrize("bulk", [False, True], ids=["add", "bulk_add"])
@pytest.mark.parametrize(
    ("sent", "synced"),
    [("Failed with error 62.", "Failed with error 7."), ("Failed with error 9.",) * 2],
    ids=["sync_author_taken", "sync_author_given"],
)
def test_a_head_that_moves_the_syncs_authorship_refuses_the_write(
    monkeypatch: pytest.MonkeyPatch, bulk: bool, sent: str, synced: str
) -> None:
    """The first plan keeps the sync as the author of a synced item's unchanged text, or
    makes the writer the author of new text, and the chunks are keyed for that author
    before the claim; the sync's write lands in between, and planned again over it the
    row takes the other author, so the write is refused for its caller to retry. A
    defect: a writer's row whose chunks hold the sync profile's keys, or a sync row
    stored unkeyed under an empty digest, which drops the item's keys."""
    _governed(monkeypatch)
    store = _sync_write(monkeypatch, "Failed with error 62.")
    seen = _contexts(monkeypatch)
    _synced_meanwhile(monkeypatch, store, synced)
    with pytest.raises(HeadMoved):
        _written(DocumentRow(**store.documents[-1]), sent, bulk=bulk)
    head = store.documents[-1]
    assert (head["content"], head["actor"]) == (synced, SYNC_WORKER_ACTOR)
    assert all(c["doc_version"] < head["version"] for c in store.chunks) and seen == []


def _document_keys(store: _Store, profile: SourceProfile) -> frozenset[str]:
    """`document_keys` of the row the store's last write stored, under `profile`."""
    row = DocumentRow(**store.documents[-1])
    assert row.hidden_json
    stored = StoredProfile(profile, 1)
    extractors = source_profile.compiled_extractors(profile).compiled
    return key_outputs.document_keys(stored, extractors, row, known_numbers={})


def test_document_keys_matches_the_write(monkeypatch: pytest.MonkeyPatch) -> None:
    _governed(monkeypatch)
    content = "Failed with error 62.\n\nerror 7\n\nRetried: error 9."
    start = content.index("error 7")
    passage = hidden_text.HiddenSpan(
        hidden_text.passage_sha256("error 7"), "vanish", "", start, start + len("error 7")
    )
    store = _sync_write(
        monkeypatch, content, hidden=hidden_text.HiddenMarks((passage,), checked=True)
    )
    written = {k for c in store.chunks for k in c["keys"]}
    assert written == {"error_code:62", "error_code:9"}
    assert _document_keys(store, KEYED) == written


def test_a_key_across_a_cut_passage_keys_as_the_served_text_reads_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The key outputs read the text a read serves, which joins the text either side of
    a passage it leaves out: the match across that place keys the chunk it starts in,
    and `document_keys` lists it, as the dry run does. A defect: the stored text before
    the passage gives `error_code:6`."""
    _governed(monkeypatch)
    content = f"Failed with error 6[x]2 today.\n\n{FILLER}"
    start = content.index("[x]")
    passage = hidden_text.HiddenSpan(
        hidden_text.passage_sha256("[x]"), "vanish", "", start, start + len("[x]")
    )
    store = _sync_write(
        monkeypatch, content, hidden=hidden_text.HiddenMarks((passage,), checked=True)
    )
    keyed = [(c["content"], c["keys"]) for c in store.chunks if c["keys"]]
    assert [(text.startswith("Failed with error 6"), keys) for text, keys in keyed] == [
        (True, ["error_code:62"])
    ]
    assert _document_keys(store, KEYED) == {"error_code:62"}


def test_a_value_hidden_first_keys_the_chunk_where_it_shows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The hidden occurrence gives no key and is not the value's one match, so the
    visible one later keys its chunk, and `document_keys` lists it; a defect: the hidden
    occurrence wins and the value keys no chunk."""
    _governed(monkeypatch)
    held = "Held: error 62."
    content = f"{held}\n\n{FILLER}\n\nThe deploy failed with error 62."
    passage = hidden_text.HiddenSpan(hidden_text.passage_sha256(held), "vanish", "", 0, len(held))
    store = _sync_write(
        monkeypatch, content, hidden=hidden_text.HiddenMarks((passage,), checked=True)
    )
    keyed = [c for c in store.chunks if c["keys"]]
    assert [(c["content"].endswith("with error 62."), c["keys"]) for c in keyed] == [
        (True, ["error_code:62"])
    ]
    assert _document_keys(store, KEYED) == {"error_code:62"}


def test_document_keys_of_an_ingested_file_are_none() -> None:
    """Its chunks follow its blocks and hold only its artifact's keys, none of a key
    output, so a check of the key outputs' keys on stored chunks finds them current; a
    defect: the keys a sync write of its text would give."""
    stored = StoredProfile(KEYED, 1)
    extractors = source_profile.compiled_extractors(KEYED).compiled
    row = DocumentRow(
        org="o",
        namespace="n",
        source_uri="doc-a",
        doc_id="d1",
        title="Plan",
        content="Failed with error 62.",
        tags=["source:decks"],
        metadata="{}",
        version=1,
        ingested_at=datetime(2026, 1, 1),
        actor=SYNC_WORKER_ACTOR,
    )
    keys = key_outputs.document_keys(stored, extractors, row, known_numbers={})
    assert keys == {"error_code:62"}
    ingested = row.model_copy(update={"format": "pdf"})
    assert key_outputs.document_keys(stored, extractors, ingested, known_numbers={}) == set()


def _holding(monkeypatch: pytest.MonkeyPatch) -> None:
    """The screen runs and the deployment holds a value it finds; the hold key and the
    held-value store are stubbed."""

    async def opened() -> bool:
        return True

    async def key() -> bytes:
        return b"k" * 32

    async def nothing(*_: Any, **__: Any) -> Any:
        return {}

    async def no_rows(*_: Any, **__: Any) -> list[dict[str, Any]]:
        return []

    monkeypatch.setattr(settings, "jwt_secret", "unit-test-secret")
    monkeypatch.setattr(settings, "knowledge_secret_policy_default", "hold")
    monkeypatch.setattr(screening, "screen_open", opened)
    monkeypatch.setattr(screening, "hold_key", key)
    for name in ("decisions_for", "insert_held", "retire_absent"):
        monkeypatch.setattr(held_items, name, nothing)
    for name in ("held_by_ref", "stored_rows"):
        monkeypatch.setattr(held_items, name, no_rows)


def test_document_keys_matches_the_write_beside_a_held_value(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A match that starts in the line break after a held value's placeholder keys the
    window it reaches, not the placeholder's, whose keys the insert clears; a defect: a
    key `document_keys` and the dry run list that no stored chunk holds."""
    _holding(monkeypatch)
    profile = SourceProfile.model_validate(
        {"extractors": [{**ERROR_KEYS, "pattern": r"\s*error (?P<code>[0-9]{1,4})\b"}]}
    )
    _governed(monkeypatch, profile)
    store = _sync_write(monkeypatch, f"Failed with error 62.\n\n{CLOUD}\nerror 9 on retry.")
    held = [c for c in store.chunks if c["hidden_reason"] == hidden_text.HELD]
    assert held and all(c["keys"] == [] for c in held)
    written = {k for c in store.chunks for k in c["keys"]}
    assert written == {"error_code:62", "error_code:9"}
    assert _document_keys(store, profile) == written


@pytest.mark.parametrize("chars", [4_096, 40_000])
async def test_key_matching_runs_in_a_worker_thread_however_short_the_text(
    monkeypatch: pytest.MonkeyPatch, chars: int
) -> None:
    """As the derive's extractors do: a deployment's rule may scan even a short text
    slowly, so no key match holds the event loop; a defect: a short write matched on
    the loop."""
    _governed(monkeypatch)
    real = key_outputs.key_spans
    ran_in: list[int] = []

    def spans(*a: Any) -> Any:
        ran_in.append(threading.get_ident())
        return real(*a)

    monkeypatch.setattr(key_outputs, "key_spans", spans)
    content = ("error 62 " + "x" * 91 + "\n")[:100] * (chars // 100)
    got = await _keyed(content)
    assert got.chunks[0].keys == ("error_code:62",)
    assert len(ran_in) == 1 and ran_in[0] != threading.get_ident()


async def test_a_large_write_matches_keys_in_one_worker_thread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A 1 MiB sync write under 64 key extractors, its one match at the start: the
    matching runs in one worker thread, and the deployment's rules read no more than
    their share of the body, so the match past it gives no key."""
    many = [{**ERROR_KEYS, "id": f"error_codes_{n}"} for n in range(64)]
    _governed(monkeypatch, SourceProfile.model_validate({"extractors": many}))
    real = key_outputs.key_spans
    threads: list[int] = []

    def spans(*a: Any) -> Any:
        threads.append(threading.get_ident())
        return real(*a)

    monkeypatch.setattr(key_outputs, "key_spans", spans)
    line = "the deploy stopped after the retry loop gave up on the queue\n"
    content = "error 62\n" + line * ((1 << 20) // len(line)) + "error 63"
    got = await _keyed(content)
    assert got.chunks[0].keys == ("error_code:62",)
    assert len(threads) == 1 and threads[0] != threading.get_ident()


async def test_a_write_compiles_and_matches_only_its_key_rules_in_one_worker_thread_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A link extractor beside a key extractor, neither checking a range: the write's key
    step is one worker-thread call, which compiles the key extractor alone; a defect: a
    thread hop to compile and another to match, or a compile of a rule no write runs."""
    _governed(monkeypatch, SourceProfile.model_validate({"extractors": [TICKETS, ERROR_KEYS]}))
    real_thread, real_compile = asyncio.to_thread, reference_rules.compiled_json
    hops: list[Callable[..., Any]] = []
    compiled: list[str] = []

    async def to_thread(fn: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Any:
        hops.append(fn)
        return await real_thread(fn, *args, **kwargs)

    def compiled_json(rule_json: str, fields: frozenset[str]) -> Any:
        compiled.append(json.loads(rule_json)["id"])
        return real_compile(rule_json, fields)

    monkeypatch.setattr(key_outputs.asyncio, "to_thread", to_thread)
    monkeypatch.setattr(reference_rules, "compiled_json", compiled_json)
    got = await _keyed("error 62 in OPS-7")
    assert got.chunks[0].keys == ("error_code:62",)
    assert hops == [key_outputs._compiled_spans] and compiled == ["error_codes"]


async def test_a_sync_write_keyed_by_no_profile_names_an_empty_digest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Its new chunks hold no key whether the profile does not decode or no source
    governs the item, so the derive stamps an empty `keys` part; a defect: None, which
    a failed wave reads as a write that stored no chunks and keeps the record's part."""

    async def unreadable(*_: Any) -> Any:
        raise ProfileUnreadable("p_reference_error_codes", "a later release's rule")

    async def ungoverned(*_: Any) -> None:
        return None

    for reader in (unreadable, ungoverned):
        monkeypatch.setattr(source_profile, "for_item", reader)
        got = await _keyed("error 62")
        assert got.chunks == [Chunk(idx=0, text="error 62")] and got.digest == ""


async def test_a_key_rule_this_build_cannot_compile_names_an_empty_digest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stored key rule this build cannot compile, a later build's, keys nothing: the
    rules it runs still key their matches, and the write names an empty `keys` digest,
    so the record reads behind on `keys` for a build that runs the rule; a defect: the
    profile's digest, which marks the record current on a rule the write never applied."""
    later = {**ERROR_KEYS, "id": "later_codes", "pattern": r"\bcode (?P<code>[0-9]{1,4})\b"}
    profile = SourceProfile.model_validate({"extractors": [ERROR_KEYS, later]})
    _governed(monkeypatch, profile)
    both = await _keyed("error 62 and code 7")
    assert both.chunks[0].keys == ("error_code:62", "error_code:7")
    assert both.digest == class_digests(profile, (KEYS_CLASS,))[KEYS_CLASS]
    real = reference_rules.compiled_json

    def compiled(rule_json: str, fields: frozenset[str]) -> Any:
        if '"later_codes"' in rule_json:
            raise ValidationError("a later release's rule")
        return real(rule_json, fields)

    monkeypatch.setattr(reference_rules, "compiled_json", compiled)
    got = await _keyed("error 62 and code 7")
    assert got.chunks[0].keys == ("error_code:62",) and got.digest == ""


RANGED: dict[str, Any] = {
    "id": "bare_keys",
    "pattern": r"(?:(?P<project>[A-Z]{2,5})/)?#(?P<number>[0-9]{1,6})\b",
    "address": {
        "template": "https://tracker.example.com/{project}/{number}",
        "context": "container",
    },
    "validators": [{"type": "range", "capture": "number", "margin": 20}],
    "output": [{"type": "key", "kind": "ticket", "capture": "number"}],
}
CONTAINER: dict[str, Any] = {
    "pattern": r"^https://tracker\.example\.com/(?P<project>[A-Z]+)/(?P<number>[0-9]+)$",
    "prefix": "https://tracker.example.com/{project}/",
}


async def test_a_range_check_of_a_key_output_reads_the_stored_highest_number(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Item 41 says #100 and #900 under a stored highest of 500 and a margin of 20: the
    write keys 100, as the derive links it, and not 900. A profile whose key outputs
    check no range reads no number, though a link output of it checks one."""
    asked: list[str] = []

    async def highest(org: str, namespace: str, prefix: str, *_: Any) -> int:
        asked.append(prefix)
        return 500

    monkeypatch.setattr(source_profile.documents_store, "highest_number", highest)
    uri = "https://tracker.example.com/OPS/41"
    content = "Fixed by #100, not #900."

    _governed(
        monkeypatch, SourceProfile.model_validate({"extractors": [RANGED], "container": CONTAINER})
    )
    got = await _keyed(content, uri=uri, namespace="ranged-keys", title="")
    assert got.chunks[0].keys == ("ticket:100",)
    assert asked == ["https://tracker.example.com/OPS/"]
    links = {**RANGED, "id": "bare_links", "output": [{"type": "link", "relation": "references"}]}
    _governed(
        monkeypatch,
        SourceProfile.model_validate({"extractors": [ERROR_KEYS, links], "container": CONTAINER}),
    )
    # another namespace, so no cached number answers in place of a read
    got = await _keyed(content, uri=uri, namespace="ranged-links", title="")
    assert got.chunks[0].keys == () and len(asked) == 1


def _key_profile(**over: Any) -> SourceProfile:
    return SourceProfile.model_validate({"extractors": [{**ERROR_KEYS, **over}]})


def _keys_digest(p: SourceProfile) -> str:
    return class_digests(p, (KEYS_CLASS,))[KEYS_CLASS]


@pytest.mark.parametrize(
    "over",
    [
        {"exclusions": {"quotes": False}},
        {"case_sensitive": False},
        {"applies_to": {"fields": ["body"]}},
        {"validators": [{"type": "known_set", "capture": "code", "values": ["62"]}]},
    ],
    ids=["exclusions", "case_sensitive", "applies_to", "validators"],
)
def test_keys_digest_covers_every_rule_field(over: dict[str, Any]) -> None:
    assert _keys_digest(_key_profile(**over)) != _keys_digest(KEYED)


def test_keys_digest_covers_the_container_but_not_trust_or_link_only_extractors() -> None:
    base = _keys_digest(KEYED)
    container = {
        "pattern": r"^https://tracker\.example\.com/(?P<project>[A-Z]+)/(?P<number>[0-9]+)$",
        "prefix": "https://tracker.example.com/{project}/",
    }
    contained = SourceProfile.model_validate({"extractors": [ERROR_KEYS], "container": container})
    assert _keys_digest(contained) != base
    trusted = SourceProfile.model_validate(
        {"extractors": [ERROR_KEYS], "trust": [{"id": "lead", "rule": "error_codes"}]}
    )
    assert _keys_digest(trusted) == base
    linked = SourceProfile.model_validate({"extractors": [ERROR_KEYS, TICKETS]})
    assert _keys_digest(linked) == base
    assert _keys_digest(SourceProfile.model_validate({"extractors": [TICKETS]})) == ""


def test_keys_digest_follows_the_order_of_the_key_extractors() -> None:
    """They share the item's match limit in profile order, so an item past the limit
    gets other keys when two trade places."""
    codes = {**ERROR_KEYS, "id": "error_codes_short", "pattern": r"\bE(?P<code>[0-9]{1,4})\b"}
    first = SourceProfile.model_validate({"extractors": [ERROR_KEYS, codes]})
    second = SourceProfile.model_validate({"extractors": [codes, ERROR_KEYS]})
    assert _keys_digest(first) != _keys_digest(second)


async def test_a_recheck_that_cuts_a_synced_text_again_keys_its_chunks_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _governed(monkeypatch)
    content = "Failed with error 62.\n\nerror 7\n\nRetried: error 9."
    start = content.index("error 7")
    passage = hidden_text.HiddenSpan(
        hidden_text.passage_sha256("error 7"), "vanish", "", start, start + len("error 7")
    )
    live = DocumentRow(
        org="o",
        namespace="n",
        source_uri="doc-a",
        doc_id="d1",
        title="Plan",
        content=content,
        tags=["source:decks"],
        metadata="{}",
        version=3,
        ingested_at=datetime(2026, 1, 1),
        revision=2,
        actor=SYNC_WORKER_ACTOR,
    )

    async def vectors(job: Any, inputs: list[str], embedder: Any, **_: Any) -> Any:
        return [[0.0] * embedder.dim for _ in inputs], 0

    async def no_maps(rows: Any) -> dict[str, Any]:
        return {}

    monkeypatch.setattr("server.embedding.get_embedder", lambda: _FakeEmbedder())
    monkeypatch.setattr(ingest_run, "_vectors", vectors)
    monkeypatch.setattr(ingest_run.discussion_writes, "head_maps", no_maps)
    rendered = hidden_text.Rendered(content, (passage,), {})
    r = ingest_run._Recheck(live, rendered, True, None, "")  # type: ignore[arg-type]
    keys = await key_outputs.key_profile(
        "o", "n", actor=SYNC_WORKER_ACTOR, source_uri="doc-a", tags=live.tags
    )
    rows, _, digest = await ingest_run._recut_rows({}, r, version=4, keys=keys)
    assert {k for row in rows for k in row["keys"]} == {"error_code:62", "error_code:9"}
    # the derive stamps the digest the new chunks were keyed under, not the record's
    assert digest == _keys_digest(KEYED)
