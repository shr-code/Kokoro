from __future__ import annotations

import logging

from kokoro.config import PrivateVectorStrategy, Settings
from kokoro.embeddings import EmbeddingProvider
from kokoro.llm import LLMProvider
from kokoro.models import (
    AuthContext,
    KokoroMetadata,
    MemoryItem,
    Privacy,
    ProfileVocabulary,
    QueryMode,
    QueryResult,
    RelationshipTriple,
    RetrievalFilters,
)
from kokoro.privacy import PrivacyRouter
from kokoro.stores import GraphStore
from kokoro.stores.vector import VectorBackend
from kokoro.vocabulary import (
    VocabularyCache,
    build_synonym_index,
    graph_query_markers,
    private_query_markers,
)

logger = logging.getLogger("kokoro.retrieval")


class RetrievalOrchestrator:
    def __init__(
        self,
        graph: GraphStore,
        hosted_vectors: VectorBackend,
        local_vectors: VectorBackend,
        hosted_embedder: EmbeddingProvider,
        local_embedder: EmbeddingProvider,
        llm: LLMProvider,
        privacy_router: PrivacyRouter,
        settings: Settings,
        vocabulary: VocabularyCache,
    ) -> None:
        self._graph = graph
        self._hosted_vectors = hosted_vectors
        self._local_vectors = local_vectors
        self._hosted_embedder = hosted_embedder
        self._local_embedder = local_embedder
        self._llm = llm
        self._privacy_router = privacy_router
        self._settings = settings
        self._vocabulary = vocabulary

    async def query(
        self,
        auth: AuthContext,
        query: str,
        filters: RetrievalFilters,
        mode: QueryMode = QueryMode.AUTO,
    ) -> QueryResult:
        vocabulary = await self._vocabulary.get(auth)
        synonyms = build_synonym_index(vocabulary)
        filters, private_scope_used = self._effective_filters(auth, query, filters, vocabulary)
        if filters.include_private:
            logger.info(
                "read include_private user=%s tenant=%s auto_escalated=%s",
                auth.user_id,
                auth.tenant_id,
                private_scope_used,
            )
        selected_mode = self._select_mode(query, mode, vocabulary)
        if selected_mode == QueryMode.GRAPH:
            items = await self._graph.search_items(auth, query, filters, synonyms)
            triples = await self._related_for_items(auth, items)
        elif selected_mode == QueryMode.SEMANTIC:
            items = await self._semantic(auth, query, filters)
            triples = []
        else:
            semantic_items = await self._semantic(auth, query, filters)
            graph_items = await self._graph.search_items(auth, query, filters, synonyms)
            items = _dedupe_items([*semantic_items, *graph_items])[: filters.limit]
            triples = await self._related_for_items(auth, items)

        items = [
            item
            for item in items
            if self._privacy_router.can_retrieve(auth, item.metadata, filters.include_private)
        ]
        hosted_safe = all(
            self._privacy_router.can_send_to_hosted_llm(item.metadata) for item in items
        )
        use_hosted_llm = hosted_safe and bool(items)
        answer = (
            await self._llm.synthesize(query, items, triples)
            if use_hosted_llm
            else _extractive_synthesis(items, triples)
        )
        return QueryResult(
            mode=selected_mode,
            answer=answer,
            items=items,
            triples=triples,
            synthesized_with_hosted_llm=use_hosted_llm,
            private_scope_used=private_scope_used,
        )

    async def _semantic(
        self, auth: AuthContext, query: str, filters: RetrievalFilters
    ) -> list[MemoryItem]:
        searches: list[tuple[VectorBackend, EmbeddingProvider, RetrievalFilters]] = []
        if filters.include_private:
            if self._settings.kokoro_private_vector_strategy == PrivateVectorStrategy.LOCAL:
                public_filters = filters.model_copy(update={"include_private": False})
                searches.append((self._hosted_vectors, self._hosted_embedder, public_filters))
                searches.append((self._local_vectors, self._local_embedder, filters))
            elif self._settings.kokoro_private_vector_strategy == PrivateVectorStrategy.HOSTED:
                searches.append((self._hosted_vectors, self._hosted_embedder, filters))
            else:
                public_filters = filters.model_copy(update={"include_private": False})
                searches.append((self._hosted_vectors, self._hosted_embedder, public_filters))
        else:
            searches.append((self._hosted_vectors, self._hosted_embedder, filters))

        items: list[MemoryItem] = []
        for backend, embedder, search_filters in searches:
            items.extend(await self._semantic_from(auth, query, search_filters, backend, embedder))
        return _dedupe_items(items)[: filters.limit]

    async def _semantic_from(
        self,
        auth: AuthContext,
        query: str,
        filters: RetrievalFilters,
        backend: VectorBackend,
        embedder: EmbeddingProvider,
    ) -> list[MemoryItem]:
        vector = (await embedder.embed([query]))[0]
        records = await backend.query(auth, vector, filters)
        items: list[MemoryItem] = []
        for record in records:
            existing = await self._graph.get_item(auth, record.id)
            if existing:
                items.append(existing.model_copy(update={"score": record.score}))
            else:
                metadata = KokoroMetadata.model_validate(record.metadata)
                items.append(MemoryItem(id=record.id, content=record.content, metadata=metadata))
        return items

    def _effective_filters(
        self,
        auth: AuthContext,
        query: str,
        filters: RetrievalFilters,
        vocabulary: ProfileVocabulary,
    ) -> tuple[RetrievalFilters, bool]:
        """Return effective filters and whether the engine auto-escalated to private scope.

        Escalation happens only when ``kokoro_auto_include_private`` is enabled AND the caller
        already holds SENSITIVE clearance AND the query text hits a profile private-query
        marker. Otherwise the caller's explicit ``include_private`` is respected unchanged.
        """
        if filters.include_private or auth.clearance != Privacy.SENSITIVE:
            return filters, False
        if not self._settings.kokoro_auto_include_private:
            return filters, False
        if _contains_marker(query, private_query_markers(vocabulary)):
            return filters.model_copy(update={"include_private": True}), True
        return filters, False

    async def _related_for_items(
        self, auth: AuthContext, items: list[MemoryItem]
    ) -> list[RelationshipTriple]:
        triples = []
        seen: set[tuple[str, str, str]] = set()
        for item in items[:5]:
            for entity_id in item.metadata.entity_ids:
                for triple in await self._graph.get_related(auth, entity_id, depth=2):
                    key = (triple.source_id, triple.relationship, triple.target_id)
                    if key not in seen:
                        seen.add(key)
                        triples.append(triple)
        return triples

    def _select_mode(self, query: str, mode: QueryMode, vocabulary: ProfileVocabulary) -> QueryMode:
        if mode != QueryMode.AUTO:
            return mode
        lowered = query.lower()
        if any(marker in lowered for marker in graph_query_markers(vocabulary)):
            return QueryMode.GRAPH
        fuzzy_markers = ["what did i say", "what do i know", "remember", "about"]
        if any(marker in lowered for marker in fuzzy_markers):
            return QueryMode.GRAPHRAG
        return QueryMode.SEMANTIC


def _dedupe_items(items: list[MemoryItem]) -> list[MemoryItem]:
    seen: set[str] = set()
    deduped: list[MemoryItem] = []
    for item in sorted(
        items,
        key=lambda candidate: (
            candidate.score or 0.0,
            candidate.metadata.reinforcement_score,
            candidate.metadata.updated,
        ),
        reverse=True,
    ):
        if item.id in seen:
            continue
        seen.add(item.id)
        deduped.append(item)
    return deduped


def _extractive_synthesis(items: list[MemoryItem], triples: list[RelationshipTriple]) -> str:
    if not items and not triples:
        return "No matching Kokoro context was found."
    snippets = [item.content.strip() for item in items[:5]]
    graph = [
        f"{triple.source_id} -[{triple.relationship}]-> {triple.target_id}"
        for triple in triples[:5]
    ]
    return "\n".join(part for part in [*snippets, *graph] if part)


def _contains_marker(query: str, markers: list[str]) -> bool:
    lowered = query.lower()
    return any(marker in lowered for marker in markers)
