"""A lexical search of a namespace after the retired-version purge, on a live Loom and
ClickHouse: forty imported documents written and replaced through the API, their
postings complete, their retired versions purged by a pass called here.

A defect this fails on: a purge that leaves the postings of the versions it deleted.
Their retirement rows are gone, so the ranking returns their ids first (the replaced
text holds the searched word three times), the row read finds no row for them, and the
search reads a second window of the ranking or returns a short page.

The postings worker runs once, before the purge, to call the namespace complete; its
check for postings whose chunks are gone never runs after it.
"""

from __future__ import annotations

import secrets
from datetime import timedelta
from typing import Any

import httpx

from server.core.ch import CHClient
from server.core.datetimes import naive_utc_now
from server.knowledge.app import lexical_leg
from server.knowledge.workers import retired_purge as worker
from tests.integration import lexical_reference
from tests.integration._resources import past_rate_limit, unique_org
from tests.integration.test_chunk_terms_ch import (
    ch,  # noqa: F401 — the fixture: the process's client, which reads the state
)
from tests.integration.test_lexical_postings_ch import (
    _complete,
    _forget,
    _leg,
    _nothing_kept,  # noqa: F401 — the fixture
    ranked_by,  # noqa: F401 — the fixture
)
from tests.integration.test_lexical_ranked_parity_ch import NS, _query, _vector
from tests.integration.test_retired_purge import _OwnOrg, _settled

DOCS = 40
TOP_K = 10
WINDOW_S = 7 * 86400


def _entries(text: str) -> list[dict[str, str]]:
    """One entry a document: `text`, then a number of filler words of its own, so no
    two documents of one write share a length or a score."""
    return [
        {"source_uri": f"kb://purge/{i:02d}", "title": "Purge", "content": text + " pad" * i}
        for i in range(DOCS)
    ]


async def _stored(ch: CHClient, org: str) -> dict[str, int]:  # noqa: F811
    """The namespace's chunk rows, the chunk rows of its postings and its retirement
    rows."""
    scope = {"org": org, "ns": NS}
    where = "WHERE org = {org:String} AND namespace = {ns:String}"
    counts = {}
    for name, sql in {
        "chunks": f"SELECT count() AS n FROM loom.chunks {where}",
        "postings": f"SELECT count() AS n FROM loom.chunk_terms FINAL {where} AND term = ''",
        "retired": f"SELECT count() AS n FROM loom.chunk_supersessions FINAL {where}",
    }.items():
        row = await ch.query_one(sql, scope)
        counts[name] = int(row["n"]) if row else 0
    return counts


async def test_search_after_a_purge_returns_a_full_page(
    control_plane_url: str,
    mint_test_token: Any,
    ch: CHClient,  # noqa: F811
    ranked_by: list[tuple[str, int]],  # noqa: F811
) -> None:
    org, run = unique_org("kpurge-postings"), secrets.token_hex(4)
    token = mint_test_token(org=org, namespaces=[NS], roles=["writer"], subject="writer")
    scope = {"org": org, "namespace": NS}
    async with httpx.AsyncClient(
        base_url=control_plane_url, timeout=120, headers={"Authorization": f"Bearer {token}"}
    ) as c:

        async def send(op: str, **body: Any) -> dict[str, Any]:
            got = await past_rate_limit(lambda: c.post(f"/v1/{op}", json={**scope, **body}))
            assert got.status_code == 200, got.text[:400]
            return dict(got.json())

        # Each document is written, then written again: forty retired versions, whose
        # text scores above the text that replaced it.
        imported = {"source_class": "imported"}
        first = await send(
            "knowledge.bulk_add", entries=_entries("zebra zebra zebra first"), **imported
        )
        model = str(first["embedding_model"])
        await send("knowledge.bulk_add", entries=_entries("zebra second"), replace=True, **imported)
        assert await _stored(ch, org) == {"chunks": 2 * DOCS, "postings": 2 * DOCS, "retired": DOCS}
        await _complete(ch, org, model)

        q = await _query(ch, org, model, ["zebra"], vector=_vector(0.3), top_k=TOP_K)
        # The writes stored each chunk's vector in its copy row alone.
        expected = await lexical_reference.page(q, ch=ch, from_copy=True)
        assert len(expected) == TOP_K
        assert all(h.content.startswith("zebra second") for h in expected)

        async def search(_uris: list[str]) -> None:
            """Between two of the pass's deletes the page is the live versions' page."""
            assert (await lexical_leg.rank(q, ch=ch)).hits == expected

        # A pass at a time by which the forty retirements are past the window. The read
        # that ends a pass names no org: a pass another test's mutation of the purged
        # tables ended is run again once that mutation is done.
        own = _OwnOrg(ch, search, org)
        result = worker.Purged(after=(org, "", "", "", 0))
        for _ in range(20):
            result = await worker.purge(
                own,
                now=naive_utc_now() + timedelta(days=8),
                window_s=WINDOW_S,
                after=result.after,
            )
            if result.stopped != "mutation":
                break
            await _settled(ch)
        assert (result.stopped, result.purged, result.postings_kept) == ("", DOCS, 0)

        # The leg, as this process reads the namespace now: one window of the ranking
        # decides the page, and no page was returned short.
        _forget()
        q = await _query(ch, org, model, ["zebra"], vector=_vector(0.3), top_k=TOP_K)
        page, sent = await _leg(ch, q, f"test.retired_purge_postings.{run}")
        assert page.hits == expected
        assert len(sent["ranking"]) == 1, [s["query"][:80] for s in sent["ranking"]]
        assert set(ranked_by) == {("postings", 1)}
        # The pass's last delete of postings is not waited for.
        await _settled(ch)
        assert await _stored(ch, org) == {"chunks": DOCS, "postings": DOCS, "retired": 0}

        # The op: a full page of the documents' live text.
        found = await send(
            "knowledge.search",
            query="zebra",
            search_mode="lexical",
            namespace_scope="this",
            collapse_sections=False,
            top_k=TOP_K,
        )
        contents = [h["content"] for h in found["results"]]
        assert len(contents) == TOP_K
        assert all(text.startswith("zebra second") for text in contents)
