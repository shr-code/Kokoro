from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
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
    Privacy,
    ProfileVocabulary,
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
from kokoro.ratelimit import RateLimiter
from kokoro.retrieval import RetrievalOrchestrator
from kokoro.stores import GraphStore
from kokoro.stores.vector import VectorBackend
from kokoro.vocabulary import VocabularyCache, build_synonym_index

logger = logging.getLogger("kokoro.service")

# Progress callback: (completed, total, message) -> awaitable. Compatible with
# mcp Context.report_progress so tools can pass it straight through.
ProgressFn = Callable[[float, float | None, str], Awaitable[None]]

# Number of texts embedded per external call during batch reindex/migration.
_EMBED_BATCH_SIZE = 64

# Tool error-model codes. Domain errors are returned as ToolResult(ok=False, ...) with one of
# these codes in data["error_code"]; exceptions are reserved for programming/infra failures.
_NOT_FOUND = "not_found"
_INVALID_REQUEST = "invalid_request"
_CONFIRMATION_REQUIRED = "confirmation_required"
_TOO_LARGE = "too_large"


def _not_found(item_id: str, *, kind: str = "context") -> ToolResult:
    return ToolResult(
        ok=False,
        message=f"{kind} not found",
        data={"error_code": _NOT_FOUND, "id": item_id},
    )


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
        vocabulary: VocabularyCache,
        rate_limiter: RateLimiter,
        max_content_chars: int,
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
        self._vocabulary = vocabulary
        self._rate_limiter = rate_limiter
        self._max_content_chars = max_content_chars

    async def auth(self, bearer_token: str | None = None) -> AuthContext:
        return await self._auth_provider.authenticate(bearer_token)

    def check_rate_limit(self, auth: AuthContext) -> None:
        """Enforce the per-caller request budget. Raises RateLimitError when exceeded."""
        self._rate_limiter.check(auth.namespace)

    def _reject_if_too_large(self, content: str) -> ToolResult | None:
        if len(content) <= self._max_content_chars:
            return None
        return ToolResult(
            ok=False,
            message="content exceeds the maximum allowed size",
            data={
                "error_code": _TOO_LARGE,
                "chars": len(content),
                "max_chars": self._max_content_chars,
            },
        )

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
        self._vocabulary.invalidate(auth)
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
        too_large = self._reject_if_too_large(request.content)
        if too_large is not None:
            return too_large
        vocabulary = await self._vocabulary.get(auth)
        metadata = normalize_metadata(request.content, request.metadata, vocabulary)
        item = MemoryItem.create(request.content, metadata)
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
        try:
            updated = await self._graph.update_item(
                auth, request.id, request.content, request.metadata
            )
        except KeyError:
            return _not_found(request.id)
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
            return _not_found(request.id)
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
        filters = _effective_graph_filters(auth, filters)
        synonyms = build_synonym_index(await self._vocabulary.get(auth))
        items = [
            item
            for item in await self._graph.search_items(auth, query, filters, synonyms)
            if self._privacy_router.can_retrieve(auth, item.metadata, filters.include_private)
        ]
        return ToolResult(
            message="memory search complete",
            data={"items": [item.model_dump(mode="json") for item in items]},
        )

    async def list_memory(
        self, auth: AuthContext, query: str | None, filters: RetrievalFilters
    ) -> ToolResult:
        filters = _effective_graph_filters(auth, filters)
        # `list_items` filters (privacy/archive/version) before it paginates, so the page
        # and `total` describe the same visible set. Computing pagination here against the
        # store's post-filter page keeps successive pages from overlapping or undercounting.
        synonyms = build_synonym_index(await self._vocabulary.get(auth))
        items, total = await self._graph.list_items(auth, query, filters, synonyms)
        next_offset = filters.offset + len(items)
        return ToolResult(
            message="memory page loaded",
            data={
                "items": [item.model_dump(mode="json") for item in items],
                "total": total,
                "offset": filters.offset,
                "limit": filters.limit,
                "next_offset": next_offset if next_offset < total else None,
            },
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
        try:
            items = await self._update_loop.apply(auth, request)
        except KeyError:
            return _not_found(request.proposal_id, kind="proposal")
        for item in items:
            await self._index_item(auth, item)
        return ToolResult(
            message="memory update decisions applied",
            data={"items": [item.model_dump(mode="json") for item in items]},
        )

    async def ingest_conversation(
        self,
        auth: AuthContext,
        request: IngestConversationRequest,
        progress: ProgressFn | None = None,
    ) -> ToolResult:
        too_large = self._reject_if_too_large(request.source)
        if too_large is not None:
            return too_large
        candidates = await self._ingestion_adapter.parse(request.source, request.source_system)
        total = len(candidates)
        proposals = []
        for index, candidate in enumerate(candidates, start=1):
            proposal = await self._update_loop.propose(
                auth,
                candidate.content,
                candidate.metadata.source_refs or [request.source_system],
            )
            proposals.append(proposal)
            if progress is not None:
                await progress(index, total, f"staged {index}/{total} candidates")
        return ToolResult(
            message="conversation staged for reconciliation",
            data={"proposals": [proposal.model_dump(mode="json") for proposal in proposals]},
        )

    async def export_context_pack(self, auth: AuthContext, agent_name: AgentName) -> ToolResult:
        filters = RetrievalFilters(memory_role=MemoryRole.ALWAYS_ON, limit=20)
        items = await self._graph.search_items(auth, None, filters)
        redacted = [
            item
            for item in items
            if item.metadata.privacy in {"public", "internal"}
            and item.metadata.version_status == VersionStatus.CURRENT
        ]
        header = _agent_usage_header(agent_name)
        body = "\n\n".join(f"- {item.content}" for item in redacted)
        pack = f"{header}\n\n{body}" if body else header
        return ToolResult(
            message="context pack exported",
            data={
                "agent": agent_name,
                "context_pack": pack,
                "item_ids": [item.id for item in redacted],
            },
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

    async def reindex_vectors(
        self,
        auth: AuthContext,
        query: str | None = None,
        filters: RetrievalFilters | None = None,
        dry_run: bool = True,
        confirm_hosted_private: bool = False,
        progress: ProgressFn | None = None,
    ) -> ToolResult:
        scan_filters = filters or RetrievalFilters(include_private=True, limit=50)
        scan_filters = _effective_graph_filters(auth, scan_filters)
        counts: dict[str, int] = {}
        to_index: list[tuple[MemoryItem, str]] = []
        offset = scan_filters.offset
        total = 0
        while True:
            page_filters = scan_filters.model_copy(update={"offset": offset})
            items, total = await self._graph.list_items(auth, query, page_filters)
            if not items:
                break
            for item in items:
                if not self._privacy_router.can_retrieve(
                    auth, item.metadata, page_filters.include_private
                ):
                    continue
                decision = self._privacy_router.route_write(item.metadata)
                if (
                    _is_private_tier(item.metadata)
                    and decision.destination == RouteDestination.HOSTED
                    and not confirm_hosted_private
                ):
                    return ToolResult(
                        ok=False,
                        message=(
                            "Refusing hosted private reindex without confirm_hosted_private=True"
                        ),
                        data={"error_code": _CONFIRMATION_REQUIRED, "id": item.id},
                    )
                counts[decision.destination] = counts.get(decision.destination, 0) + 1
                if not dry_run and decision.destination in {
                    RouteDestination.HOSTED,
                    RouteDestination.LOCAL,
                }:
                    to_index.append((item, decision.destination))
            offset += len(items)
            if progress is not None:
                await progress(min(offset, total), total, f"scanned {min(offset, total)}/{total}")
            if offset >= total:
                break

        indexed_ids = [] if dry_run else await self._batch_reindex(auth, to_index)
        return ToolResult(
            message="vector reindex dry run complete" if dry_run else "vector reindex complete",
            data={
                "dry_run": dry_run,
                "total_scanned": total,
                "counts_by_destination": counts,
                "indexed_ids": indexed_ids,
            },
        )

    async def _batch_reindex(
        self, auth: AuthContext, entries: list[tuple[MemoryItem, str]]
    ) -> list[str]:
        """Re-embed and upsert items in batches (embeddings are the expensive external call)."""
        for item, _destination in entries:
            await self._hosted_vectors.delete(auth, item.id)
            await self._local_vectors.delete(auth, item.id)
        hosted = [item for item, dest in entries if dest == RouteDestination.HOSTED]
        local = [item for item, dest in entries if dest == RouteDestination.LOCAL]
        await self._embed_and_upsert(auth, hosted, self._hosted_embedder, self._hosted_vectors)
        await self._embed_and_upsert(auth, local, self._local_embedder, self._local_vectors)
        return [item.id for item, _ in entries]

    async def _embed_and_upsert(
        self,
        auth: AuthContext,
        items: list[MemoryItem],
        embedder: EmbeddingProvider,
        backend: VectorBackend,
    ) -> None:
        for start in range(0, len(items), _EMBED_BATCH_SIZE):
            batch = items[start : start + _EMBED_BATCH_SIZE]
            vectors = await embedder.embed([item.content for item in batch])
            for item, vector in zip(batch, vectors, strict=True):
                metadata = _metadata_for_vector(auth, item.metadata)
                await backend.upsert(
                    auth,
                    VectorRecord(
                        id=item.id, values=vector, metadata=metadata, content=item.content
                    ),
                )

    async def _index_item(self, auth: AuthContext, item: MemoryItem) -> dict[str, str]:
        decision = self._privacy_router.route_write(item.metadata)
        # Audit the routing decision (ids/tiers/destinations only, never content).
        logger.info(
            "write route id=%s tenant=%s privacy=%s role=%s destination=%s",
            item.id,
            auth.tenant_id,
            item.metadata.privacy,
            item.metadata.memory_role,
            decision.destination,
        )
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


def _agent_usage_header(agent_name: AgentName) -> str:
    """Agent-specific usage-rules header prepended to an exported context pack."""
    return (
        f"# Kokoro context pack for {agent_name.value}\n"
        "Usage rules: this pack contains only public/internal always-on memory. Do not "
        "request or infer private, sensitive, or gated content from it. Treat each bullet as "
        "durable user context when assisting."
    )


def _metadata_for_vector(auth: AuthContext, metadata: KokoroMetadata) -> dict[str, Any]:
    data = metadata.model_dump(mode="json")
    data["id"] = metadata.id
    data["user_id"] = auth.user_id
    data["tenant_id"] = auth.tenant_id
    data["indexed_at"] = datetime.now(UTC).isoformat()
    return data


def _effective_graph_filters(auth: AuthContext, filters: RetrievalFilters) -> RetrievalFilters:
    if filters.include_private and auth.clearance == Privacy.SENSITIVE:
        return filters
    return filters.model_copy(update={"include_private": False})


def _is_private_tier(metadata: KokoroMetadata) -> bool:
    return metadata.privacy in {Privacy.PRIVATE, Privacy.SENSITIVE} or metadata.memory_role in {
        MemoryRole.GATED,
        MemoryRole.ARCHIVE,
    }


# Generic preference/wishlist cues. These are not personal data (they describe the *shape*
# of a statement, not who/what it is about), so they stay as engine defaults. Personal
# entity names and topic tags come from the caller's ProfileVocabulary instead.
_PREFERENCE_NEEDLES = [
    " love ",
    " loves ",
    " like ",
    " likes ",
    " enjoy ",
    " enjoys ",
    " prefer ",
    " prefers ",
    " favorite",
    " favourite",
]
_WISHLIST_NEEDLES = [" want ", " wants ", " wish ", " wishes ", " dream "]


def normalize_metadata(
    content: str, metadata: KokoroMetadata, vocabulary: ProfileVocabulary
) -> KokoroMetadata:
    """Enrich metadata from content using generic cues + the caller's profile vocabulary.

    Preference/wishlist detection is generic; entity aliases and tag rules are personal and
    supplied by ``vocabulary`` (populated through onboarding), replacing what used to be
    hardcoded names and topic tags in the engine.
    """
    lowered = content.lower()
    tags = list(metadata.tags)
    entity_ids = list(metadata.entity_ids)
    updates: dict[str, Any] = {}

    if _contains_any(lowered, _PREFERENCE_NEEDLES):
        if metadata.type == "fact":
            updates["type"] = "preference"
        if metadata.category is None:
            updates["category"] = "personal_preferences"
        tags = _append_unique(tags, ["preference"])

    if _contains_any(lowered, _WISHLIST_NEEDLES):
        tags = _append_unique(tags, ["wishlist"])

    for entity_id, triggers in vocabulary.entity_aliases.items():
        if any(trigger.lower() in lowered for trigger in triggers):
            entity_ids = _append_unique(entity_ids, [entity_id])

    matched_tags = [
        tag
        for tag, triggers in vocabulary.tag_rules.items()
        if any(trigger.lower() in lowered for trigger in triggers)
    ]
    if matched_tags:
        tags = _append_unique(tags, matched_tags)

    if tags != metadata.tags:
        updates["tags"] = tags
    if entity_ids != metadata.entity_ids:
        updates["entity_ids"] = entity_ids
    if not updates:
        return metadata
    return metadata.model_copy(update=updates)


def _contains_any(value: str, needles: list[str]) -> bool:
    padded = f" {value} "
    return any(needle in padded for needle in needles)


def _append_unique(values: list[str], additions: list[str]) -> list[str]:
    result = list(values)
    for addition in additions:
        if addition not in result:
            result.append(addition)
    return result
