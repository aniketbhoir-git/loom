"""A repository's documents.

Repository documents live in the trunk code namespace
(`server/code/app/repo_scope.py`). Ordinary documents inherit the repository's
access. Mirrored documents keep their source's permissions for each reader.

Under a code scope the repository's documents join `loom_search`'s knowledge
section, and `code.context_pack` returns them as its `docs` section. Every
read passes the gate for the current principal first and is bounded; a
failure answers nothing, never an error — the leg is additive.
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
from collections.abc import Sequence
from contextlib import nullcontext
from typing import TYPE_CHECKING, Any, TypedDict

from server.code.domain.index.repo_documents import KIND_TAG
from server.core import label_scope, leg_work
from server.core.background import gather_or_cancel
from server.core.diagnostics import private_work
from server.core.read_envelope import CoverageNotes
from server.core.ttl_cache import TtlCache
from server.knowledge.api.models_knowledge import (
    KnowledgeListInput,
    KnowledgeSearchInput,
    KnowledgeSearchOutput,
    _SearchHit,
)
from server.knowledge.app import field_masking, hit_copies, lexical_leg, source_publication
from server.knowledge.app.facet_reads import FacetAsk
from server.knowledge.domain.search_order import relevance_key
from server.observability import degradations
from server.settings import settings

log = logging.getLogger("loom.repo_docs")


if TYPE_CHECKING:
    from collections.abc import Coroutine

    from server.knowledge.app.knowledge_search import CheckedSearch, SearchRequest, SearchScope
    from server.knowledge.app.source_access import ReadPlan
    from server.knowledge.app.source_list_proofs import ListProofs
    from server.knowledge.app.source_search_proofs import SearchProofs
    from server.knowledge.domain.hit_folding import CopyKey


@dataclasses.dataclass(frozen=True)
class RepoSearchRequest:
    base: SearchRequest
    extra: SearchRequest | None
    repo_namespace: str
    extra_deadline: float
    # Whether resolving the repository's search failed, which leaves no `extra`
    dropped: bool = False

    @property
    def namespaces(self) -> list[str]:
        return list(
            dict.fromkeys((*self.base.namespaces, *(self.extra.namespaces if self.extra else ())))
        )

    def wider(self, top_k: int) -> RepoSearchRequest:

        def resize(request: SearchRequest, size: int) -> SearchRequest:
            # The first search counted the facets: a wider one keeps their filter alone.
            return dataclasses.replace(
                request,
                input=request.input.model_copy(update={"top_k": size}, deep=True),
                facets=dataclasses.replace(request.facets, count_fields=()),
            )

        return RepoSearchRequest(
            resize(self.base, top_k),
            resize(self.extra, max(1, min(top_k, 20))) if self.extra is not None else None,
            self.repo_namespace,
            asyncio.get_running_loop().time() + settings.knowledge_repo_docs_timeout_s,
            self.dropped,
        )


@dataclasses.dataclass
class RepoSearch:
    request: RepoSearchRequest
    base: CheckedSearch
    extra: CheckedSearch | None
    # The notes its legs made while they ran, their renders' groups among them
    held: degradations.Held = dataclasses.field(default_factory=lambda: degradations.Held([]))
    # Whether the repository's leg was dropped and the answer may say so (`_note_dropped`)
    dropped: bool = False

    _lost: bool = dataclasses.field(default=False, init=False)
    _base_used: bool = dataclasses.field(default=False, init=False)
    _extra_used: bool = dataclasses.field(default=False, init=False)
    _checking: asyncio.Lock = dataclasses.field(
        default_factory=asyncio.Lock, init=False, repr=False
    )

    @property
    def lost(self) -> bool:
        return self._lost or any(child.lost for child in self.children)

    def wider(self, top_k: int) -> RepoSearchRequest:
        """The request of a wider page of this search, whose searches reuse the rewrite
        leg this one resolved: no second model call, and the same leg for both pages."""
        request = self.request.wider(top_k)
        return dataclasses.replace(
            request, base=dataclasses.replace(request.base, rewrite=self.base.rewrite)
        )

    def fresh(self) -> bool:
        """Check retained permissions and additive timing without another await."""
        if self.lost:
            return False
        if (
            self.extra is not None
            and self.extra.proofs is not None
            and asyncio.get_running_loop().time() >= self.request.extra_deadline
        ):
            return False
        return all(child.proofs is None or child.proofs.fresh() for child in self.children)

    async def _renew_extra(self, *, ordinary: bool = False) -> None:
        extra = self.extra
        if extra is None:
            return
        try:
            if extra.proofs is None:
                # A cached ordinary reply needs no further permission or provider work.
                await extra.ordinary() if ordinary else await extra.current()
            else:
                if asyncio.get_running_loop().time() >= self.request.extra_deadline:
                    raise TimeoutError()
                async with asyncio.timeout_at(self.request.extra_deadline):
                    if ordinary:
                        await extra.ordinary()
                    else:
                        await extra.current()
        except Exception as e:  # noqa: BLE001 — an additive renewal failure leaves the base search intact
            self.dropped = _note_dropped("repo_docs_dropped", e, marked=self.base.marked)
            self._lost |= extra.lost
            extra.discard()
            self.extra = None
            log.info("repo docs search did not answer")

    def _drop_expired_extra(self) -> None:
        if (
            self.extra is not None
            and self.extra.proofs is not None
            and asyncio.get_running_loop().time() >= self.request.extra_deadline
        ):
            self._lost |= self.extra.lost
            self.extra.discard()
            self.extra = None

    def discard(self) -> None:
        """Take its legs' notes back, its renders' with them: the caller serves nothing
        of this search."""
        self.held.swap([])
        for child in self.children:
            child.discard()

    async def _ordinary(self) -> KnowledgeSearchOutput:
        self._lost = True
        await gather_or_cancel(self.base.ordinary(), self._renew_extra(ordinary=True))
        self._drop_expired_extra()
        return self.output

    async def ordinary(self) -> KnowledgeSearchOutput:
        async with self._checking:
            with private_work() if self.base.marked else nullcontext():
                return await self._ordinary()

    async def current(self) -> KnowledgeSearchOutput:
        """Renew both legs without charging the base to the additive deadline."""
        async with self._checking:
            with private_work() if self.base.marked else nullcontext():
                if self.lost:
                    return await self._ordinary()
                await self._renew_extra()
                await self.base.current()
                if self.lost or any(
                    child.proofs is not None and not child.proofs.fresh() for child in self.children
                ):
                    return await self._ordinary()
                self._drop_expired_extra()
                return self.output

    @property
    def children(self) -> tuple[CheckedSearch, ...]:
        return (self.base, self.extra) if self.extra is not None else (self.base,)

    @property
    def publication_proofs(self) -> tuple[SearchProofs, ...]:
        children = ((self.base,) if self._base_used else ()) + (
            (self.extra,) if self._extra_used and self.extra is not None else ()
        )
        return tuple(child.proofs for child in children if child.proofs is not None)

    @property
    def output(self) -> KnowledgeSearchOutput:
        extra = (
            []
            if self.extra is None
            else [
                hit
                if hit.namespace
                else hit.model_copy(update={"namespace": self.request.repo_namespace})
                for hit in self.extra.output.results
            ]
        )
        output, sources = _merge_output(
            self.base.output,
            extra,
            self.request.base.input,
            base_seen=self.base.output._seen_copies,
            extra_seen=frozenset() if self.extra is None else self.extra.output._seen_copies,
        )
        if self.extra is not None:
            # A new slot: this property is read again, and the base output's slot must not grow.
            output = output.model_copy()
            output._coverage_notes = CoverageNotes.joined(
                self.base.output._coverage_notes, self.extra.output._coverage_notes
            )
            # A repository ranking that read a sample leaves the merged answer incomplete.
            output._lexical = lexical_leg.first_path([output._lexical, self.extra.output._lexical])
            # A cold repository read makes the merged answer's reads cold.
            output._tier = leg_work.colder([output._tier, self.extra.output._tier])
            # Both searches take the same literal fields: they differ only when one's
            # literal leg failed.
            if self.extra.output._literal == "dropped":
                output._literal = "dropped"
            # The archived hits the repository leg's `lifecycle` left out count as the
            # base's do, and each option it served otherwise is named once.
            output._archived_trimmed += self.extra.output._archived_trimmed
            output._no_created_at += self.extra.output._no_created_at
            output.applied = output.applied + [
                a for a in self.extra.output.applied if a not in output.applied
            ]
        elif self.dropped:
            output = output.model_copy()
            output._repo_dropped = True
        used = {id(hit) for hit in sources}
        self._base_used = self.base.metadata_uses_mirrors or any(
            id(hit) in used for hit in self.base.output.results
        )
        self._extra_used = any(id(hit) in used for hit in extra)
        return output


def repo_input(input: KnowledgeSearchInput, repo_namespace: str) -> KnowledgeSearchInput:
    """The search of `repo_namespace`'s documents that joins the search `input` asks for,
    leaving out the refs it leaves out and folding copies as it does; a parked page reads
    the repository's document refs under its filters."""
    return KnowledgeSearchInput(
        org=input.org,
        namespace=repo_namespace,
        query=input.query,
        top_k=max(1, min(int(input.top_k), 20)),
        namespace_scope="this",
        # The repository's documents join a search whatever tags it asks for, but never
        # one carrying a tag the caller left out, nor one dated outside its window or its
        # literal filters.
        exclude_tags=list(input.exclude_tags),
        since=input.since,
        until=input.until,
        date=input.date,
        contains=input.contains,
        contains_whole=input.contains_whole,
        match=input.match,
        uri_prefix=list(input.uri_prefix),
        literal=input.literal,
        # Nor one outside its document filters; its hits are ranked, narrowed, folded and
        # dressed as the search's are.
        session_ids=list(input.session_ids),
        source_classes=list(input.source_classes),
        formats=list(input.formats),
        block_types=list(input.block_types),
        search_mode=input.search_mode,
        lexical_weight=input.lexical_weight,
        narrow_spans=input.narrow_spans,
        collapse_sections=input.collapse_sections,
        # A model reranker or a brute-force scan (`brute_force`) would outlast this
        # additive leg's deadline.
        rerank="none",
        lifecycle=input.lifecycle,
        exclude=list(input.exclude),
        dedupe=input.dedupe,
        collapse_documents=input.collapse_documents,
        # Its hits rank by the search's preferences and rewrite leg, which
        # `run_repo_search` resolves once for both searches.
        prefer=list(input.prefer),
        rewrite=input.rewrite,
        fields=input.fields,
    )


async def resolve_repo_search(
    input: KnowledgeSearchInput, *, repo_namespace: str, scope: SearchScope | None = None
) -> RepoSearchRequest:
    """The search `input` asks for, over `scope` when given (`resolve_search`), and the
    search of `repo_namespace`'s documents that joins it. They do not join a search with
    a source filter, since they belong to no source, nor one with a link filter, which is
    compiled over the base scope alone, nor one ordered by date: ranked by relevance and
    past its cursor, they would break its order and come back on every page."""
    from server.knowledge.app.knowledge_search import link_filtered, resolve_search

    input = input.model_copy(deep=True)
    base = await resolve_search(input, scope=scope)
    extra, dropped = None, False
    deadline = asyncio.get_running_loop().time() + settings.knowledge_repo_docs_timeout_s
    joins = not (input.sources or input.kinds or link_filtered(input)) and input.order != "recent"
    if repo_namespace and input.query.strip() and joins:
        try:
            async with asyncio.timeout_at(deadline):
                extra = await resolve_search(repo_input(input, repo_namespace))
            # Its documents pass the caller's facet conditions too, resolved against the
            # sources the caller reads; the base search counts the facets.
            extra = dataclasses.replace(extra, facets=FacetAsk(filters=base.facets.filters))
        except Exception:  # noqa: BLE001 — an additive scope failure leaves the base search intact
            degradations.partial("knowledge", "repo_docs_dropped")
            dropped = True
            log.info("repo docs search did not answer")
    return RepoSearchRequest(base, extra, repo_namespace, deadline, dropped)


def _note_dropped(effect: str, e: BaseException, *, marked: bool) -> bool:
    """Name a dropped additive leg, except a timeout under a plan that reads mirrors: the
    leg's mirror candidate checks run inside its bound, and how long they take depends on
    documents the caller may not see, of which the answer says nothing
    (docs/architecture/document-sources.md). The leg is dropped either way. Whether it
    named it: an empty answer's `searched` counts a leg it did not name as read."""
    if marked and isinstance(e, TimeoutError):
        return False
    degradations.partial("knowledge", effect)
    return True


async def search_repo_docs(
    request: RepoSearchRequest, plan: ReadPlan
) -> tuple[CheckedSearch | None, bool]:
    """Run the resolved additive leg within its remaining scope-and-search budget: its
    search, None when none joins or it was dropped, and `RepoSearch.dropped`."""
    from server.knowledge.app.knowledge_search import run_checked_search

    if request.extra is None:
        return None, request.dropped
    try:
        if asyncio.get_running_loop().time() >= request.extra_deadline:
            raise TimeoutError()
        async with asyncio.timeout_at(request.extra_deadline):
            return await run_checked_search(request.extra, plan), False
    except Exception as e:  # noqa: BLE001 — a failed additive search cannot expose private details
        log.info("repo docs search did not answer")
        return None, _note_dropped("repo_docs_dropped", e, marked=plan.marked)


async def run_repo_search(request: RepoSearchRequest, plan: ReadPlan) -> RepoSearch:
    from server.knowledge.app.knowledge_search import run_checked_search

    if any(child.input.org != plan.org for child in (request.base, request.extra) if child):
        raise ValueError("document read scope changed")
    with private_work() if plan.marked else nullcontext():
        # A search that fails lists nothing its legs noted: the caller names the failure.
        with degradations.scoped() as legs:
            request = await _rewritten(request)
            reads: tuple[Coroutine[Any, Any, Any], ...] = (
                run_checked_search(request.base, plan),
                search_repo_docs(request, plan),
            )
            base, (extra, dropped) = await gather_or_cancel(*reads)
        return RepoSearch(request, base, extra, degradations.hold(legs), dropped)


async def _rewritten(request: RepoSearchRequest) -> RepoSearchRequest:
    """`request` with the rewrite leg of a search joined to a repository's documents
    resolved once for both searches, in the scope of the plan they run under, as a search
    that joins none resolves its own (`run_checked_search`): the merge orders their hits
    by fused score (`merge_hits`), so a repository hit ranked without the leg would fall
    below the hits it lifted. As there, the model call runs beside the query's embedding,
    which both searches reuse, and an embedding that fails the search cancels it. Neither
    counts against the repository's deadline, and a wider page, which carries the leg its
    first page resolved, makes no model call."""
    from server.embedding import get_embedder
    from server.knowledge.app import rewrite_leg
    from server.knowledge.app.knowledge_search import embed_query

    if (
        request.extra is None
        or request.base.rewrite is not None
        or request.base.input.rewrite != "on"
    ):
        return request
    loop = asyncio.get_running_loop()
    started = loop.time()
    reads: tuple[Coroutine[Any, Any, Any], ...] = (
        embed_query(get_embedder(), request.base.input.query),
        rewrite_leg.resolve(request.base.input),
    )
    query_vec, rewrite = await gather_or_cancel(*reads)
    vec = tuple(query_vec)
    return RepoSearchRequest(
        dataclasses.replace(request.base, query_vec=vec, rewrite=rewrite),
        dataclasses.replace(request.extra, query_vec=vec, rewrite=rewrite),
        request.repo_namespace,
        request.extra_deadline + loop.time() - started,
    )


def merge_hits(base: list[_SearchHit], extra: list[_SearchHit]) -> list[_SearchHit]:
    """One knowledge list, uncut: both legs' hits, one per (namespace, document, chunk),
    the literal matches first, then by fused score, then similarity, the noise sections
    last (`noise_last`) but never ahead of a literal match (`literal_first`)."""
    from server.knowledge.app.knowledge_search import literal_first, noise_last

    seen: set[tuple[str, str, int]] = set()
    out: list[_SearchHit] = []
    for h in sorted([*base, *extra], key=relevance_key, reverse=True):
        key = _key(h)
        if key in seen:
            continue
        seen.add(key)
        out.append(h)
    return literal_first(noise_last(out))


def _key(hit: _SearchHit) -> tuple[str, str, int]:
    return (hit.namespace, hit.source_uri, hit.chunk_idx)


async def knowledge_with_repo_docs(
    know_input: KnowledgeSearchInput, *, repo_namespace: str
) -> KnowledgeSearchOutput:
    """Merge checked base and repository searches after their final shared barrier."""
    from server.knowledge.app.source_access import prepare

    request = await resolve_repo_search(know_input, repo_namespace=repo_namespace)
    plan = await prepare(know_input.org, request.namespaces)
    with private_work() if plan.marked else nullcontext():
        result = await run_repo_search(request, plan)
        output = await result.current()
        for proof in result.publication_proofs:
            source_publication.retain(proof)
        return output


def _merge_output(
    base: KnowledgeSearchOutput,
    extra: list[_SearchHit],
    input: KnowledgeSearchInput,
    *,
    base_seen: frozenset[CopyKey],
    extra_seen: frozenset[CopyKey],
) -> tuple[KnowledgeSearchOutput, list[_SearchHit]]:
    """The base search's answer `base` with the repository's hits `extra` merged in, the
    copies across the two served as `input` asks (`hit_copies.serve_joined`), and the
    hits of both it serves, whose searches' proofs the answer holds. Each search left out
    the copies of the hits it saw; a hit sharing what a hit the other search saw shares
    with its copies (`base_seen`, `extra_seen`: each search's `_seen_copies`) is left out
    here, and not replaced: each search cut its page to `top_k` before the merge, so the
    page can hold fewer. The passages bots or agents wrote are ordered by
    `machine_authored` (`machine_order`) before the cut, as each search ordered its own."""
    from server.knowledge.app.knowledge_search import literal_first, machine_order, noise_last

    own = hit_copies.drop_seen(base.results, (), extra_seen) if extra_seen else base.results
    extra = hit_copies.drop_seen(extra, (), base_seen) if base_seen else extra
    if not extra and len(own) == len(base.results):
        return base, base.results
    top_k, mode = max(1, int(input.top_k)), input.machine_authored
    merged = machine_order(merge_hits(own, extra), mode) if extra else own
    if extra and base.reranked_by:
        # Scores select repository hits; the base reranker's order stays intact.
        listed = {_key(h) for h in own}
        repo = [h for h in merged[:top_k] if _key(h) not in listed]
        page = machine_order(literal_first(noise_last([*own[: top_k - len(repo)], *repo])), mode)
        on_page = {id(h) for h in page}
        merged = [*page, *(h for h in merged if id(h) not in on_page)]
    results, sources = hit_copies.serve_joined(input, merged)
    output = base.model_copy(
        update={"results": results, "dedupe_collapsed": hit_copies.folds(results)}
    )
    return output, sources


class RepoDoc(TypedDict):
    source_uri: str
    title: str
    description: str


DOCS_SECTION_MAX_TOKENS = 300
DOCS_SECTION_MAX_DOCS = 12
# (org, code namespace, limit) -> the documents of an unmarked listing read under the plain
# namespace filter, the same for every reader of the namespace.
_LIST_CACHE: TtlCache[tuple[str, str, int], list[RepoDoc]] = TtlCache(
    lambda: settings.knowledge_repo_docs_list_ttl_s, name="knowledge.repo_docs", maxsize=10_000
)


@dataclasses.dataclass(frozen=True)
class RepoListing:
    namespace: str
    docs: list[RepoDoc]
    proof: ListProofs | None = None


async def list_repo_docs(
    org: str,
    code_namespace: str,
    *,
    limit: int = DOCS_SECTION_MAX_DOCS,
    timeout_s: float | None = None,
) -> RepoListing:
    """Return repository titles with the physical owners of the selected page."""
    if timeout_s is None:
        timeout_s = settings.knowledge_repo_docs_timeout_s
    from server.code.app.repo_scope import readable_repo_namespace

    ns = await readable_repo_namespace(org, code_namespace)
    if not ns:
        return RepoListing("", [])
    marked = False
    try:
        from server.knowledge.app.document_reads import resolve_list, run_checked_list
        from server.knowledge.app.source_access import prepare
        from server.knowledge.app.source_read_results import settle

        async with asyncio.timeout(timeout_s):
            request = await resolve_list(
                KnowledgeListInput(
                    org=org,
                    namespace=ns,
                    limit=max(1, min(int(limit), 50)),
                    fields=["source_uri", "title", "description"],
                    # The documents made from the repository's files are found by
                    # search; this lists the ones people attached.
                    tags_none=[KIND_TAG],
                )
            )
            plan = await prepare(org, list(request.namespaces))
            marked = plan.marked
            # A reader whose label scope narrows the listing neither reads nor fills the
            # cache, so no reader is served another's rows.
            shared = not marked and (await label_scope.scope(org, request.namespaces)).plain
            if shared:
                hit = _LIST_CACHE.get((org, ns, limit))
                if hit is not None:
                    return RepoListing(ns, await _masked(org, ns, hit))
            checked = await run_checked_list(request, plan, living=False)
            await settle([checked])
        # Check retained deadlines after the timeout context has finished its cleanup.
        if checked.proofs is not None and not checked.proofs.fresh():
            await checked.ordinary()
        if plan.marked:  # kept by no one: masked as a list's rows, a copy by its mirror
            await field_masking.mask_list_rows(org, checked.output.rows)
        docs = [
            RepoDoc(source_uri=r.source_uri, title=r.title, description=r.description)
            for r in checked.output.rows
        ]
        if shared:  # kept unmasked, as every caller shares it; masked per serve
            _LIST_CACHE.put((org, ns, limit), docs)
        if not plan.marked:
            docs = await _masked(org, ns, docs)
    except Exception as e:  # noqa: BLE001 — a failed additive listing cannot expose private details
        _note_dropped("repo_docs_unlisted", e, marked=marked)
        log.info("repo docs listing did not answer")
        return RepoListing(ns, [])
    proof = checked.proofs
    if proof is not None:
        # The docs section uses page rows/counts, never knowledge.list's cursor.
        proof = proof.selected({(ns, row.source_uri) for row in checked.output.rows})
    return RepoListing(ns, list(docs), proof)


async def _masked(org: str, ns: str, docs: Sequence[RepoDoc]) -> list[RepoDoc]:
    """`docs`, the namespace's own documents, with the values of each one's classed fields
    the caller may not read masked in its title and description (`field_masking`)."""
    texts = await field_masking.mask_texts(
        org, [((ns, d["source_uri"]), (d["title"], d["description"])) for d in docs], "list"
    )
    return [
        RepoDoc(source_uri=d["source_uri"], title=title, description=description)
        for d, (title, description) in zip(docs, texts, strict=True)
    ]


def reset_cache_for_tests() -> None:
    _LIST_CACHE.clear()


def docs_section(ns: str, docs: list[RepoDoc], max_tokens: int) -> str:
    """The context pack's `Repository docs` section: one line per document
    — what it is and where to read it — within `max_tokens` (the pack's
    estimate, 4 characters a token); "" when there are none."""
    if not ns or not docs or max_tokens < 0:
        return ""
    head = (
        f"## Repository docs ({ns})\n"
        f"Read one with knowledge.get(namespace={ns!r}, source_uri=…); "
        "loom_search in this checkout searches them.\n"
    )
    lines: list[str] = []
    budget = max_tokens * 4 - len(head)
    for d in docs:
        title = d.get("title") or d.get("source_uri") or ""
        desc = (d.get("description") or "").replace("\n", " ").strip()
        line = f"- {title} — {d.get('source_uri')}" + (f": {desc[:160]}" if desc else "")
        if max_tokens and budget - len(line) - 1 < 0:
            lines.append(f"- … {len(docs) - len(lines)} more (knowledge.list on {ns})")
            break
        budget -= len(line) + 1
        lines.append(line)
    return head + "\n".join(lines) if lines else ""
