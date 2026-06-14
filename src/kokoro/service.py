from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from kokoro.auth import AuthProvider
from kokoro.embeddings import EmbeddingProvider
from kokoro.ingest import IngestionAdapter
from kokoro.memory import MemoryUpdateLoop
from kokoro.models import (
    AgentName,
    ApplyMemoryUpdateRequest,
    AuthContext,
    CorrectionRequest,
    IngestConversationRequest,
    KokoroMetadata,
    MemoryItem,
    MemoryRole,
    OnboardingAnswers,
    OnboardingQuestion,
    QueryMode,
    QueryResult,
    RetrievalFilters,
    RouteDestination,
    StoreContextRequest,
    ToolResult,
    UpdateContextRequest,
    VectorRecord,
    VersionStatus,
)
from kokoro.privacy import PrivacyRouter
from kokoro.retrieval import RetrievalOrchestrator
from kokoro.stores import GraphStore
from kokoro.stores.vector import VectorBackend


class KokoroService:
    def __init__(
        self,
        auth_provider: AuthProvider,
        graph: GraphStore,
        hosted_vectors: VectorBackend,
        local_vectors: VectorBackend,
        hosted_embedder: EmbeddingProvider,
        local_embedder: EmbeddingProvider,
        privacy_router: PrivacyRouter,
        retrieval: RetrievalOrchestrator,
        update_loop: MemoryUpdateLoop,
        ingestion_adapter: IngestionAdapter,
    ) -> None:
        self._auth_provider = auth_provider
        self._graph = graph
        self._hosted_vectors = hosted_vectors
        self._local_vectors = local_vectors
        self._hosted_embedder = hosted_embedder
        self._local_embedder = local_embedder
        self._privacy_router = privacy_router
        self._retrieval = retrieval
        self._update_loop = update_loop
        self._ingestion_adapter = ingestion_adapter

    async def auth(self, bearer_token: str | None = None) -> AuthContext:
        return await self._auth_provider.authenticate(bearer_token)

    async def ping(self) -> ToolResult:
        return ToolResult(message="kokoro is awake", data={"service": "kokoro"})

    async def onboard(
        self, auth: AuthContext, answers: dict[str, Any] | OnboardingAnswers | None = None
    ) -> ToolResult:
        profile = await self._graph.get_profile(auth)
        if answers is None and profile is None:
            return ToolResult(
                message="profile not found; answer onboarding questions",
                data={"questions": [question.model_dump() for question in onboarding_questions()]},
            )
        if answers is None and profile:
            return ToolResult(
                message="profile already exists",
                data={"profile": profile.model_dump(mode="json")},
            )
        parsed = (
            answers
            if isinstance(answers, OnboardingAnswers)
            else OnboardingAnswers.model_validate(answers)
        )
        profile = await self._graph.save_profile(auth, parsed)
        return ToolResult(
            message="profile created",
            data={"profile": profile.model_dump(mode="json")},
        )

    async def get_profile(self, auth: AuthContext) -> ToolResult:
        profile = await self._graph.get_profile(auth)
        if profile is None:
            return await self.onboard(auth, None)
        return ToolResult(
            message="profile loaded",
            data={"profile": profile.model_dump(mode="json")},
        )

    async def store_context(self, auth: AuthContext, request: StoreContextRequest) -> ToolResult:
        item = MemoryItem.create(request.content, request.metadata)
        stored = await self._graph.upsert_item(auth, item)
        vector_status = await self._index_item(auth, stored)
        return ToolResult(
            message="context stored",
            data={"item": stored.model_dump(mode="json"), "vector_status": vector_status},
        )

    async def query_context(
        self,
        auth: AuthContext,
        query: str,
        filters: RetrievalFilters | None = None,
        mode: QueryMode = QueryMode.AUTO,
    ) -> QueryResult:
        return await self._retrieval.query(auth, query, filters or RetrievalFilters(), mode)

    async def update_context(self, auth: AuthContext, request: UpdateContextRequest) -> ToolResult:
        updated = await self._graph.update_item(auth, request.id, request.content, request.metadata)
        await self._hosted_vectors.delete(auth, request.id)
        await self._local_vectors.delete(auth, request.id)
        vector_status = await self._index_item(auth, updated)
        return ToolResult(
            message="context updated",
            data={"item": updated.model_dump(mode="json"), "vector_status": vector_status},
        )

    async def correct_context(self, auth: AuthContext, request: CorrectionRequest) -> ToolResult:
        current = await self._graph.get_item(auth, request.id)
        if current is None:
            raise KeyError(request.id)
        patch = {
            "confidence": "confirmed",
            "source_refs": sorted(set(current.metadata.source_refs + request.evidence)),
            "evidence_count": current.metadata.evidence_count + len(set(request.evidence)),
            "reinforcement_score": max(0.0, current.metadata.reinforcement_score - 0.2),
        }
        return await self.update_context(
            auth,
            UpdateContextRequest(id=request.id, content=request.correction, metadata=patch),
        )

    async def search_memory(
        self, auth: AuthContext, query: str | None, filters: RetrievalFilters
    ) -> ToolResult:
        items = [
            item
            for item in await self._graph.search_items(auth, query, filters)
            if self._privacy_router.can_retrieve(auth, item.metadata, filters.include_private)
        ]
        return ToolResult(
            message="memory search complete",
            data={"items": [item.model_dump(mode="json") for item in items]},
        )

    async def get_entity(self, auth: AuthContext, entity_id: str) -> ToolResult:
        entity = await self._graph.get_entity(auth, entity_id)
        if entity is None:
            return ToolResult(ok=False, message="entity not found", data={"entity_id": entity_id})
        return ToolResult(message="entity loaded", data={"entity": entity.model_dump(mode="json")})

    async def get_related(self, auth: AuthContext, entity_id: str, depth: int = 1) -> ToolResult:
        triples = await self._graph.get_related(auth, entity_id, depth)
        return ToolResult(
            message="related graph loaded",
            data={"triples": [triple.model_dump(mode="json") for triple in triples]},
        )

    async def propose_memory_update(
        self, auth: AuthContext, summary: str, evidence_refs: list[str]
    ) -> ToolResult:
        proposal = await self._update_loop.propose(auth, summary, evidence_refs)
        return ToolResult(
            message="memory update proposal staged",
            data={"proposal": proposal.model_dump(mode="json")},
        )

    async def apply_memory_update(
        self, auth: AuthContext, request: ApplyMemoryUpdateRequest
    ) -> ToolResult:
        items = await self._update_loop.apply(auth, request)
        for item in items:
            await self._index_item(auth, item)
        return ToolResult(
            message="memory update decisions applied",
            data={"items": [item.model_dump(mode="json") for item in items]},
        )

    async def ingest_conversation(
        self, auth: AuthContext, request: IngestConversationRequest
    ) -> ToolResult:
        candidates = await self._ingestion_adapter.parse(request.source, request.source_system)
        proposals = []
        for candidate in candidates:
            proposal = await self._update_loop.propose(
                auth,
                candidate.content,
                candidate.metadata.source_refs or [request.source_system],
            )
            proposals.append(proposal)
        return ToolResult(
            message="conversation staged for reconciliation",
            data={"proposals": [proposal.model_dump(mode="json") for proposal in proposals]},
        )

    async def export_context_pack(self, auth: AuthContext, agent_name: AgentName) -> ToolResult:
        del agent_name
        filters = RetrievalFilters(memory_role=MemoryRole.ALWAYS_ON, limit=20)
        items = await self._graph.search_items(auth, None, filters)
        redacted = [
            item
            for item in items
            if item.metadata.privacy in {"public", "internal"}
            and item.metadata.version_status == VersionStatus.CURRENT
        ]
        pack = "\n\n".join(f"- {item.content}" for item in redacted)
        return ToolResult(
            message="context pack exported",
            data={"context_pack": pack, "item_ids": [item.id for item in redacted]},
        )

    async def delete_context(
        self,
        auth: AuthContext,
        item_id: str,
        reason: str | None = None,
    ) -> ToolResult:
        await self._hosted_vectors.delete(auth, item_id)
        await self._local_vectors.delete(auth, item_id)
        deleted = await self._graph.delete_item(auth, item_id)
        return ToolResult(
            ok=deleted,
            message="context hard-deleted" if deleted else "context not found",
            data={"id": item_id, "reason": reason},
        )

    async def _index_item(self, auth: AuthContext, item: MemoryItem) -> dict[str, str]:
        decision = self._privacy_router.route_write(item.metadata)
        if decision.destination in {RouteDestination.GRAPH_ONLY, RouteDestination.EXCLUDED}:
            return {"destination": decision.destination, "reason": decision.reason}
        metadata = _metadata_for_vector(auth, item.metadata)
        if decision.destination == RouteDestination.HOSTED:
            vector = (await self._hosted_embedder.embed([item.content]))[0]
            await self._hosted_vectors.upsert(
                auth,
                VectorRecord(id=item.id, values=vector, metadata=metadata, content=item.content),
            )
        elif decision.destination == RouteDestination.LOCAL:
            vector = (await self._local_embedder.embed([item.content]))[0]
            await self._local_vectors.upsert(
                auth,
                VectorRecord(id=item.id, values=vector, metadata=metadata, content=item.content),
            )
        return {"destination": decision.destination, "reason": decision.reason}


def onboarding_questions() -> list[OnboardingQuestion]:
    return [
        OnboardingQuestion(
            id="goals",
            title="Goals",
            prompt="What should Kokoro help you remember and improve?",
            stores_as="profile.goals[]",
        ),
        OnboardingQuestion(
            id="what_to_store",
            title="What To Store",
            prompt="Which kinds of context should Kokoro store?",
            stores_as="Category seeds",
        ),
        OnboardingQuestion(
            id="categories",
            title="Data Categories",
            prompt="Name the main memory categories and labels.",
            stores_as="Category nodes",
            response_type="object",
        ),
        OnboardingQuestion(
            id="metadata_fields",
            title="Metadata Fields",
            prompt="Which fields matter per category?",
            stores_as="Category.metadata_schema",
            response_type="object",
        ),
        OnboardingQuestion(
            id="privacy_rules",
            title="Privacy Rules",
            prompt="Which categories are private, sensitive, or gated?",
            stores_as="profile.privacy_rules",
            response_type="object",
        ),
        OnboardingQuestion(
            id="update_policy",
            title="Update Policy",
            prompt="How should Kokoro handle possible memory updates?",
            stores_as="profile.update_policy",
            response_type="choice",
            choices=["ask-me", "auto-update", "keep-both"],
        ),
    ]


def _metadata_for_vector(auth: AuthContext, metadata: KokoroMetadata) -> dict[str, Any]:
    data = metadata.model_dump(mode="json")
    data["id"] = metadata.id
    data["user_id"] = auth.user_id
    data["tenant_id"] = auth.tenant_id
    data["indexed_at"] = datetime.now(UTC).isoformat()
    return data
