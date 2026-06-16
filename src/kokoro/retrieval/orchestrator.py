from __future__ import annotations

from kokoro.embeddings import EmbeddingProvider
from kokoro.llm import LLMProvider
from kokoro.models import (
    AuthContext,
    KokoroMetadata,
    MemoryItem,
    QueryMode,
    QueryResult,
    RelationshipTriple,
    RetrievalFilters,
)
from kokoro.privacy import PrivacyRouter
from kokoro.stores import GraphStore
from kokoro.stores.vector import VectorBackend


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
    ) -> None:
        self._graph = graph
        self._hosted_vectors = hosted_vectors
        self._local_vectors = local_vectors
        self._hosted_embedder = hosted_embedder
        self._local_embedder = local_embedder
        self._llm = llm
        self._privacy_router = privacy_router

    async def query(
        self,
        auth: AuthContext,
        query: str,
        filters: RetrievalFilters,
        mode: QueryMode = QueryMode.AUTO,
    ) -> QueryResult:
        selected_mode = self._select_mode(query, mode)
        if selected_mode == QueryMode.GRAPH:
            items = await self._graph.search_items(auth, query, filters)
            triples = await self._related_for_items(auth, items)
        elif selected_mode == QueryMode.SEMANTIC:
            items = await self._semantic(auth, query, filters)
            triples = []
        else:
            semantic_items = await self._semantic(auth, query, filters)
            graph_items = await self._graph.search_items(auth, query, filters)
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
        )

    async def _semantic(
        self, auth: AuthContext, query: str, filters: RetrievalFilters
    ) -> list[MemoryItem]:
        hosted_query = not filters.include_private
        embedder = self._hosted_embedder if hosted_query else self._local_embedder
        vector = (await embedder.embed([query]))[0]
        backend = self._hosted_vectors if hosted_query else self._local_vectors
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

    def _select_mode(self, query: str, mode: QueryMode) -> QueryMode:
        if mode != QueryMode.AUTO:
            return mode
        lowered = query.lower()
        graph_markers = [
            "relationship",
            "related",
            "depends",
            "dependency",
            "current status",
            "pipeline",
            "next action",
            "who is",
            "people",
            "person",
            "family",
            "sister",
            "brother",
            "favorite",
            "favourite",
            "fav",
            "food",
            "foods",
            "veggie",
            "vegetable",
            "prefer",
            "preference",
            "likes",
            "at company",
        ]
        if any(marker in lowered for marker in graph_markers):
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
