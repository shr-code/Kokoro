from __future__ import annotations

import logging
from dataclasses import dataclass

from kokoro.auth import AuthProvider, ClerkAuthProvider, EnvAuthProvider
from kokoro.config import AuthProviderName, Settings, StoreBackend, get_settings
from kokoro.embeddings import EmbeddingProvider, LocalHashEmbeddingProvider, OpenAIEmbeddingProvider
from kokoro.ingest import ManualIngestionAdapter
from kokoro.llm import ExtractiveLLMProvider, GroqLLMProvider, LLMProvider
from kokoro.logging_config import configure_logging
from kokoro.memory import MemoryUpdateLoop
from kokoro.privacy import PrivacyRouter
from kokoro.ratelimit import RateLimiter
from kokoro.retrieval import RetrievalOrchestrator
from kokoro.service import KokoroService
from kokoro.stores import GraphStore, InMemoryGraphStore, Neo4jGraphStore
from kokoro.stores.vector import LocalVectorBackend, PineconeBackend, VectorBackend
from kokoro.vocabulary import VocabularyCache

logger = logging.getLogger("kokoro.app")


@dataclass
class AppContainer:
    settings: Settings
    auth_provider: AuthProvider
    graph: GraphStore
    hosted_vectors: VectorBackend
    local_vectors: VectorBackend
    hosted_embedder: EmbeddingProvider
    local_embedder: EmbeddingProvider
    llm: LLMProvider
    privacy_router: PrivacyRouter
    retrieval: RetrievalOrchestrator
    update_loop: MemoryUpdateLoop
    service: KokoroService


def build_container(settings: Settings | None = None) -> AppContainer:
    resolved = settings or get_settings()
    configure_logging(resolved.kokoro_log_level)
    strict = resolved.kokoro_env == "production" or resolved.kokoro_strict_providers

    auth_provider: AuthProvider
    if resolved.kokoro_auth_provider == AuthProviderName.CLERK:
        auth_provider = ClerkAuthProvider(resolved)
    else:
        auth_provider = EnvAuthProvider(resolved)

    graph: GraphStore
    if resolved.kokoro_store_backend == StoreBackend.NEO4J:
        graph = Neo4jGraphStore(resolved)
    else:
        graph = InMemoryGraphStore()

    hosted_vectors: VectorBackend
    if strict:
        hosted_vectors = PineconeBackend(resolved)
    else:
        try:
            hosted_vectors = PineconeBackend(resolved)
        except ValueError as exc:
            logger.warning("pinecone unavailable, using ephemeral local vectors: %s", exc)
            hosted_vectors = LocalVectorBackend()

    local_vectors = LocalVectorBackend()

    hosted_embedder: EmbeddingProvider
    if strict:
        hosted_embedder = OpenAIEmbeddingProvider(resolved)
    else:
        try:
            hosted_embedder = OpenAIEmbeddingProvider(resolved)
        except ValueError as exc:
            logger.warning("openai embeddings unavailable, using local hash embedder: %s", exc)
            hosted_embedder = LocalHashEmbeddingProvider(resolved.openai_embedding_dimensions)
    local_embedder = LocalHashEmbeddingProvider(resolved.openai_embedding_dimensions)

    try:
        llm: LLMProvider = GroqLLMProvider(resolved)
    except ValueError as exc:
        logger.warning("groq synthesis unavailable, using extractive synthesis: %s", exc)
        llm = ExtractiveLLMProvider()

    privacy_router = PrivacyRouter(resolved)
    vocabulary = VocabularyCache(graph)
    retrieval = RetrievalOrchestrator(
        graph=graph,
        hosted_vectors=hosted_vectors,
        local_vectors=local_vectors,
        hosted_embedder=hosted_embedder,
        local_embedder=local_embedder,
        llm=llm,
        privacy_router=privacy_router,
        settings=resolved,
        vocabulary=vocabulary,
    )
    update_loop = MemoryUpdateLoop(graph)
    service = KokoroService(
        auth_provider=auth_provider,
        graph=graph,
        hosted_vectors=hosted_vectors,
        local_vectors=local_vectors,
        hosted_embedder=hosted_embedder,
        local_embedder=local_embedder,
        privacy_router=privacy_router,
        retrieval=retrieval,
        update_loop=update_loop,
        ingestion_adapter=ManualIngestionAdapter(),
        vocabulary=vocabulary,
        rate_limiter=RateLimiter(resolved.rate_limit_per_minute),
        max_content_chars=resolved.kokoro_max_content_chars,
    )
    logger.info(
        "container ready env=%s strict=%s store=%s vector_strategy=%s auth=%s "
        "hosted_vectors=%s hosted_embedder=%s llm=%s",
        resolved.kokoro_env,
        strict,
        resolved.kokoro_store_backend,
        resolved.kokoro_private_vector_strategy,
        resolved.kokoro_auth_provider,
        type(hosted_vectors).__name__,
        type(hosted_embedder).__name__,
        type(llm).__name__,
    )
    return AppContainer(
        settings=resolved,
        auth_provider=auth_provider,
        graph=graph,
        hosted_vectors=hosted_vectors,
        local_vectors=local_vectors,
        hosted_embedder=hosted_embedder,
        local_embedder=local_embedder,
        llm=llm,
        privacy_router=privacy_router,
        retrieval=retrieval,
        update_loop=update_loop,
        service=service,
    )
