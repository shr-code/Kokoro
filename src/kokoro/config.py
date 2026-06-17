from __future__ import annotations

from enum import StrEnum
from functools import lru_cache

from pydantic import AnyHttpUrl, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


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
    kokoro_store_backend: StoreBackend = StoreBackend.MEMORY
    kokoro_private_vector_strategy: PrivateVectorStrategy = PrivateVectorStrategy.GRAPH_ONLY
    kokoro_auth_provider: AuthProviderName = AuthProviderName.ENV
    kokoro_local_user_id: str = "local-user"
    kokoro_local_tenant_id: str = "local-tenant"
    kokoro_public_url: str = "http://localhost:8000"
    port: int = Field(default=8000, validation_alias="PORT")

    clerk_issuer: str | None = None
    clerk_audience: str | None = None
    clerk_jwks_url: str | None = None
    clerk_authorized_parties: str | None = None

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

    @property
    def authorized_parties(self) -> list[str]:
        if not self.clerk_authorized_parties:
            return []
        return [
            party.strip() for party in self.clerk_authorized_parties.split(",") if party.strip()
        ]

    @property
    def public_mcp_url(self) -> AnyHttpUrl | None:
        if not self.kokoro_public_url:
            return None
        return AnyHttpUrl(self.kokoro_public_url)


@lru_cache
def get_settings() -> Settings:
    return Settings()
