from __future__ import annotations

from enum import StrEnum
from functools import lru_cache

from pydantic import AnyHttpUrl, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from kokoro.models import Privacy


class StoreBackend(StrEnum):
    MEMORY = "memory"
    NEO4J = "neo4j"


class AuthProviderName(StrEnum):
    ENV = "env"
    CLERK = "clerk"


class PrivateVectorStrategy(StrEnum):
    GRAPH_ONLY = "graph_only"
    LOCAL = "local"
    HOSTED = "hosted"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="",
        extra="ignore",
        case_sensitive=False,
    )

    kokoro_env: str = "local"
    kokoro_transport: str = "stdio"
    kokoro_log_level: str = "INFO"
    # When true (or when kokoro_env == "production"), missing hosted provider credentials fail
    # at startup instead of silently falling back to in-process/ephemeral backends.
    kokoro_strict_providers: bool = False
    kokoro_store_backend: StoreBackend = StoreBackend.MEMORY
    kokoro_private_vector_strategy: PrivateVectorStrategy = PrivateVectorStrategy.GRAPH_ONLY
    kokoro_auth_provider: AuthProviderName = AuthProviderName.ENV
    kokoro_local_user_id: str = "local-user"
    kokoro_local_tenant_id: str = "local-tenant"
    kokoro_public_url: str = "http://localhost:8000"
    port: int = Field(default=8000, validation_alias="PORT")

    # When true, a query whose text contains profile private-query markers is broadened to
    # include private/sensitive memory (only if the caller already has SENSITIVE clearance).
    # Default false: private scope must be requested explicitly.
    kokoro_auto_include_private: bool = False

    clerk_secret_key: str | None = None
    clerk_api_base_url: str = "https://api.clerk.com/v1"
    kokoro_mcp_shared_secret: str | None = None
    kokoro_clerk_user_id: str | None = None
    kokoro_clerk_tenant_id: str | None = None
    # Clearance granted to Clerk-authenticated callers; hosted deployments can pin this lower.
    kokoro_clerk_clearance: Privacy = Privacy.SENSITIVE

    neo4j_uri: str | None = None
    neo4j_user: str | None = None
    neo4j_password: str | None = None
    neo4j_database: str = "neo4j"

    pinecone_api_key: str | None = None
    pinecone_index: str = "kokoro"
    pinecone_cloud: str = "aws"
    pinecone_region: str = "us-east-1"

    openai_api_key: str | None = None
    openai_embedding_model: str = "text-embedding-3-small"
    openai_embedding_dimensions: int = 1536

    groq_api_key: str | None = None
    groq_model: str = "llama-3.1-8b-instant"

    rate_limit_per_minute: int = 120
    # Reject store_context/ingest_conversation content longer than this many characters.
    kokoro_max_content_chars: int = 100_000
    # Timeout (seconds) applied to external provider calls (Neo4j/OpenAI/Groq).
    kokoro_external_timeout_seconds: float = 30.0
    # If set, FileIngestionAdapter may only read files under this root directory.
    kokoro_ingest_root: str | None = None

    @property
    def public_mcp_url(self) -> AnyHttpUrl | None:
        if not self.kokoro_public_url:
            return None
        return AnyHttpUrl(self.kokoro_public_url)


@lru_cache
def get_settings() -> Settings:
    return Settings()
