from __future__ import annotations

import argparse
import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any, Literal, cast

from mcp.server.auth.provider import AccessToken, TokenVerifier
from mcp.server.auth.settings import AuthSettings
from mcp.server.fastmcp import Context, FastMCP
from pydantic import AnyHttpUrl

from kokoro.app import AppContainer, build_container
from kokoro.auth import AuthError
from kokoro.config import get_settings
from kokoro.models import (
    AgentName,
    ApplyMemoryUpdateRequest,
    CorrectionRequest,
    IngestConversationRequest,
    OnboardingAnswers,
    QueryMode,
    RetrievalFilters,
    StoreContextRequest,
    UpdateContextRequest,
)

if TYPE_CHECKING:
    FastContext = Context[Any, Any, Any]
else:
    FastContext = Context
TransportName = Literal["stdio", "streamable-http"]

logger = logging.getLogger("kokoro.server")


KOKORO_INSTRUCTIONS = (
    "Kokoro provides user-specific context memory. Load kokoro://context/bootstrap first. "
    "Use graph-first tools for entity, relationship, tracker, current-status, and pipeline "
    "questions. Respect privacy tiers: private, sensitive, gated, and archive content must "
    "not be sent to hosted services unless an explicit tool response says it is safe."
)


class KokoroTokenVerifier(TokenVerifier):
    def __init__(self, container: AppContainer) -> None:
        self._container = container

    async def verify_token(self, token: str) -> AccessToken | None:
        try:
            auth = await self._container.auth_provider.authenticate(token)
        except AuthError as exc:
            logger.info("token verification rejected: %s", exc)
            return None
        except Exception:
            logger.exception("unexpected error during token verification")
            return None
        return AccessToken(
            token=token,
            client_id=auth.user_id,
            scopes=auth.scopes or ["kokoro"],
            expires_at=auth.expires_at,
        )


def create_mcp(container: AppContainer | None = None) -> FastMCP:
    app_container = container or build_container()
    settings = app_container.settings
    auth_kwargs: dict[str, Any] = {}
    if settings.kokoro_auth_provider == "clerk":
        auth_kwargs = {
            "token_verifier": KokoroTokenVerifier(app_container),
            "auth": AuthSettings(
                issuer_url=AnyHttpUrl(settings.kokoro_public_url),
                resource_server_url=AnyHttpUrl(settings.kokoro_public_url),
                required_scopes=["kokoro"],
            ),
        }

    @asynccontextmanager
    async def lifespan(_server: FastMCP) -> AsyncIterator[AppContainer]:
        # Create graph constraints (Neo4j) / run startup hooks, then release the driver
        # on shutdown. No-ops for the in-memory backend.
        await app_container.graph.initialize()
        try:
            yield app_container
        finally:
            await app_container.graph.close()

    mcp = FastMCP(
        "Kokoro",
        instructions=KOKORO_INSTRUCTIONS,
        json_response=True,
        host="0.0.0.0",
        port=settings.port,
        lifespan=lifespan,
        **auth_kwargs,
    )
    service = app_container.service

    async def authed(
        ctx: FastContext,
        handler: Callable[[Any], Awaitable[Any]],
    ) -> dict[str, Any]:
        auth = await service.auth(_bearer_from_context(ctx))
        result = await handler(auth)
        if hasattr(result, "model_dump"):
            return cast(dict[str, Any], result.model_dump(mode="json"))
        return cast(dict[str, Any], result)

    @mcp.tool()
    async def ping() -> dict[str, Any]:
        """Return a lightweight health check."""
        return (await service.ping()).model_dump(mode="json")

    @mcp.tool()
    async def onboard(
        ctx: FastContext,
        answers: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Create a profile from structured onboarding answers, or return onboarding questions."""
        return await authed(
            ctx,
            lambda auth: service.onboard(
                auth, OnboardingAnswers.model_validate(answers) if answers is not None else None
            ),
        )

    @mcp.tool()
    async def get_profile(ctx: FastContext) -> dict[str, Any]:
        """Return the caller's profile, categories, preferences, and privacy rules."""
        return await authed(ctx, service.get_profile)

    @mcp.tool()
    async def store_context(
        ctx: FastContext,
        content: str,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Store canonical context and privacy-route vector indexing."""
        request = StoreContextRequest(content=content, metadata=metadata or {})
        return await authed(ctx, lambda auth: service.store_context(auth, request))

    @mcp.tool()
    async def query_context(
        ctx: FastContext,
        query: str,
        filters: dict[str, Any] | None = None,
        mode: str = "auto",
    ) -> dict[str, Any]:
        """Retrieve memory using semantic, graph, or GraphRAG routing."""
        parsed_filters = RetrievalFilters.model_validate(filters or {})
        parsed_mode = QueryMode(mode)
        return await authed(
            ctx,
            lambda auth: service.query_context(auth, query, parsed_filters, parsed_mode),
        )

    @mcp.tool()
    async def update_context(
        ctx: FastContext,
        id: str,
        content: str,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Supersede a context item with a new current version."""
        return await authed(
            ctx,
            lambda auth: service.update_context(
                auth, UpdateContextRequest(id=id, content=content, metadata=metadata)
            ),
        )

    @mcp.tool()
    async def correct_context(
        ctx: FastContext,
        id: str,
        correction: str,
        evidence: list[str] | None = None,
    ) -> dict[str, Any]:
        """Correct an incorrect memory item and re-index the new version."""
        return await authed(
            ctx,
            lambda auth: service.correct_context(
                auth, CorrectionRequest(id=id, correction=correction, evidence=evidence or [])
            ),
        )

    @mcp.tool()
    async def search_memory(
        ctx: FastContext,
        query: str | None = None,
        filters: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Search canonical memory by text and metadata filters."""
        parsed_filters = RetrievalFilters.model_validate(filters or {})
        return await authed(
            ctx,
            lambda auth: service.search_memory(auth, query, parsed_filters),
        )

    @mcp.tool()
    async def list_memory(
        ctx: FastContext,
        query: str | None = None,
        filters: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """List canonical memory with pagination, counts, and optional private inclusion."""
        parsed_filters = RetrievalFilters.model_validate(filters or {})
        return await authed(
            ctx,
            lambda auth: service.list_memory(auth, query, parsed_filters),
        )

    @mcp.tool()
    async def get_entity(ctx: FastContext, entity_id: str) -> dict[str, Any]:
        """Return one canonical entity with facts and relationships."""
        return await authed(ctx, lambda auth: service.get_entity(auth, entity_id))

    @mcp.tool()
    async def get_related(
        ctx: FastContext,
        entity_id: str,
        depth: int = 1,
    ) -> dict[str, Any]:
        """Return relationship triples near an entity."""
        return await authed(ctx, lambda auth: service.get_related(auth, entity_id, depth))

    @mcp.tool()
    async def propose_memory_update(
        ctx: FastContext,
        summary: str,
        evidence_refs: list[str] | None = None,
    ) -> dict[str, Any]:
        """Stage a source-backed memory proposal without writing canonical memory."""
        return await authed(
            ctx, lambda auth: service.propose_memory_update(auth, summary, evidence_refs or [])
        )

    @mcp.tool()
    async def apply_memory_update(
        ctx: FastContext,
        proposal_id: str,
        decisions: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Apply accept/reject/keep-both decisions to a staged proposal."""
        return await authed(
            ctx,
            lambda auth: service.apply_memory_update(
                auth, ApplyMemoryUpdateRequest(proposal_id=proposal_id, decisions=decisions)
            ),
        )

    @mcp.tool()
    async def ingest_conversation(
        ctx: FastContext,
        source: str,
        source_system: str,
    ) -> dict[str, Any]:
        """Stage a chat, email, or export source for reconciliation."""
        return await authed(
            ctx,
            lambda auth: service.ingest_conversation(
                auth, IngestConversationRequest(source=source, source_system=source_system)
            ),
        )

    @mcp.tool()
    async def export_context_pack(
        ctx: FastContext,
        agent_name: str = "generic",
    ) -> dict[str, Any]:
        """Export a compact, redacted context pack for an MCP client."""
        return await authed(
            ctx, lambda auth: service.export_context_pack(auth, AgentName(agent_name))
        )

    @mcp.tool()
    async def delete_context(
        ctx: FastContext,
        id: str,
        reason: str | None = None,
    ) -> dict[str, Any]:
        """Hard-delete an item from graph and vector backends."""
        return await authed(ctx, lambda auth: service.delete_context(auth, id, reason))

    def require_resource_name(actual: str, expected: str) -> None:
        if actual != expected:
            raise ValueError(f"Unknown Kokoro resource: {actual}")

    @mcp.resource("kokoro://profile/{name}")
    async def profile_resource(ctx: FastContext, name: str) -> str:
        require_resource_name(name, "universal")
        return str(await get_profile(ctx))

    @mcp.resource("kokoro://memory/{status}")
    async def memory_resource(ctx: FastContext, status: str) -> str:
        if status not in {"confirmed", "unresolved"}:
            raise ValueError(f"Unknown Kokoro memory resource: {status}")
        return str(await search_memory(ctx, None, {"confidence": status}))

    @mcp.resource("kokoro://graph/{name}")
    async def relationships_resource(ctx: FastContext, name: str) -> str:
        require_resource_name(name, "relationships")
        return str(await search_memory(ctx, None, {"type": "tracker"}))

    @mcp.resource("kokoro://context/{name}")
    async def bootstrap_resource(ctx: FastContext, name: str) -> str:
        require_resource_name(name, "bootstrap")
        return str(await export_context_pack(ctx, "generic"))

    return mcp


def _bearer_from_context(ctx: Any) -> str | None:
    request_context = getattr(ctx, "request_context", None)
    for attr in ["access_token", "token"]:
        token_obj = getattr(request_context, attr, None)
        if isinstance(token_obj, str):
            return token_obj
        token = getattr(token_obj, "token", None)
        if token:
            return str(token)
    request = getattr(request_context, "request", None)
    headers = getattr(request, "headers", None)
    if headers:
        try:
            return cast(str | None, headers.get("authorization") or headers.get("Authorization"))
        except AttributeError:
            return None
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Kokoro MCP server")
    parser.add_argument("--transport", choices=["stdio", "streamable-http"], default=None)
    args = parser.parse_args()
    settings = get_settings()
    mcp = create_mcp(build_container(settings))
    transport = cast(TransportName, args.transport or settings.kokoro_transport)
    mcp.run(transport=transport)


if __name__ == "__main__":
    main()
