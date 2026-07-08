from __future__ import annotations

from typing import Any

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations

from kokoro.models import (
    AgentName,
    IngestConversationRequest,
    OnboardingAnswers,
    RetrievalFilters,
    ToolResult,
)
from kokoro.service import KokoroService
from kokoro.tools._helpers import FastContext, run_authed

_READ_ONLY = ToolAnnotations(readOnlyHint=True)
_DESTRUCTIVE = ToolAnnotations(destructiveHint=True)


def register(mcp: FastMCP, service: KokoroService) -> None:
    @mcp.tool(annotations=_READ_ONLY)
    async def ping() -> ToolResult:
        """Return a lightweight health check."""
        return await service.ping()

    @mcp.tool()
    async def onboard(
        ctx: FastContext,
        answers: dict[str, Any] | None = None,
    ) -> ToolResult:
        """Create a profile from structured onboarding answers, or return onboarding questions."""
        return await run_authed(
            service,
            ctx,
            lambda auth: service.onboard(
                auth, OnboardingAnswers.model_validate(answers) if answers is not None else None
            ),
        )

    @mcp.tool(annotations=_READ_ONLY)
    async def get_profile(ctx: FastContext) -> ToolResult:
        """Return the caller's profile, categories, preferences, and privacy rules."""
        return await run_authed(service, ctx, service.get_profile)

    @mcp.tool()
    async def ingest_conversation(
        ctx: FastContext,
        source: str,
        source_system: str,
    ) -> ToolResult:
        """Stage a chat, email, or export source for reconciliation into proposals."""
        request = IngestConversationRequest(source=source, source_system=source_system)
        return await run_authed(
            service,
            ctx,
            lambda auth: service.ingest_conversation(auth, request, progress=ctx.report_progress),
        )

    @mcp.tool(annotations=_READ_ONLY)
    async def export_context_pack(
        ctx: FastContext,
        agent_name: str = "generic",
    ) -> ToolResult:
        """Export a compact, redacted context pack with an agent-specific usage header."""
        return await run_authed(
            service, ctx, lambda auth: service.export_context_pack(auth, AgentName(agent_name))
        )

    @mcp.tool(annotations=_DESTRUCTIVE)
    async def reindex_vectors(
        ctx: FastContext,
        query: str | None = None,
        filters: dict[str, Any] | None = None,
        dry_run: bool = True,
        confirm_hosted_private: bool = False,
    ) -> ToolResult:
        """Re-embed and re-index memory into vector backends.

        Defaults to a dry run. Reindexing private/sensitive items to hosted vectors requires
        confirm_hosted_private=true; otherwise the call is refused with error_code
        confirmation_required.
        """
        parsed_filters = RetrievalFilters.model_validate(filters) if filters is not None else None
        return await run_authed(
            service,
            ctx,
            lambda auth: service.reindex_vectors(
                auth,
                query=query,
                filters=parsed_filters,
                dry_run=dry_run,
                confirm_hosted_private=confirm_hosted_private,
                progress=ctx.report_progress,
            ),
        )
