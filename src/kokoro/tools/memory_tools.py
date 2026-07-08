from __future__ import annotations

from typing import Any

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations

from kokoro.models import (
    CorrectionRequest,
    QueryMode,
    QueryResult,
    RetrievalFilters,
    StoreContextRequest,
    ToolResult,
    UpdateContextRequest,
)
from kokoro.service import KokoroService
from kokoro.tools._helpers import FastContext, run_authed

_READ_ONLY = ToolAnnotations(readOnlyHint=True)
_IDEMPOTENT = ToolAnnotations(idempotentHint=True)
_DESTRUCTIVE = ToolAnnotations(destructiveHint=True, idempotentHint=True)


def register(mcp: FastMCP, service: KokoroService) -> None:
    @mcp.tool()
    async def store_context(
        ctx: FastContext,
        content: str,
        metadata: dict[str, Any] | None = None,
    ) -> ToolResult:
        """Store a new canonical memory item and privacy-route its vector indexing.

        Private/sensitive/gated content is never sent to hosted services unless the
        deployment opts in; see the privacy tier of the returned item.
        """
        request = StoreContextRequest(content=content, metadata=metadata or {})
        return await run_authed(service, ctx, lambda auth: service.store_context(auth, request))

    @mcp.tool(
        annotations=_READ_ONLY,
        description=(
            "Answer a question from memory using semantic, graph, or GraphRAG retrieval plus "
            "synthesis. Pass filters.include_private=true (requires clearance) to consult "
            "private memory; the result's private_scope_used flags any auto-escalation."
        ),
    )
    async def query_context(
        ctx: FastContext,
        query: str,
        filters: dict[str, Any] | None = None,
        mode: str = "auto",
    ) -> QueryResult:
        parsed_filters = RetrievalFilters.model_validate(filters or {})
        parsed_mode = QueryMode(mode)
        return await run_authed(
            service,
            ctx,
            lambda auth: service.query_context(auth, query, parsed_filters, parsed_mode),
        )

    @mcp.tool(
        annotations=_READ_ONLY,
        description=(
            "Filtered lookup of raw memory items by text and metadata (type/category/tags/"
            "privacy). Returns items only, no synthesis. Use query_context to answer a question; "
            "use list_memory to browse with totals."
        ),
    )
    async def search_memory(
        ctx: FastContext,
        query: str | None = None,
        filters: dict[str, Any] | None = None,
    ) -> ToolResult:
        parsed_filters = RetrievalFilters.model_validate(filters or {})
        return await run_authed(
            service, ctx, lambda auth: service.search_memory(auth, query, parsed_filters)
        )

    @mcp.tool(
        annotations=_READ_ONLY,
        description=(
            "Paginated browse of canonical memory with total count and next_offset. Returns raw "
            "items (no synthesis). Honors include_private for clearance-holding callers."
        ),
    )
    async def list_memory(
        ctx: FastContext,
        query: str | None = None,
        filters: dict[str, Any] | None = None,
    ) -> ToolResult:
        parsed_filters = RetrievalFilters.model_validate(filters or {})
        return await run_authed(
            service, ctx, lambda auth: service.list_memory(auth, query, parsed_filters)
        )

    @mcp.tool(annotations=_IDEMPOTENT)
    async def update_context(
        ctx: FastContext,
        id: str,
        content: str,
        metadata: dict[str, Any] | None = None,
    ) -> ToolResult:
        """Supersede a context item with a new current version (prior version retained)."""
        return await run_authed(
            service,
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
    ) -> ToolResult:
        """Correct an incorrect memory item and re-index the corrected version."""
        return await run_authed(
            service,
            ctx,
            lambda auth: service.correct_context(
                auth, CorrectionRequest(id=id, correction=correction, evidence=evidence or [])
            ),
        )

    @mcp.tool(annotations=_DESTRUCTIVE)
    async def delete_context(
        ctx: FastContext,
        id: str,
        reason: str | None = None,
    ) -> ToolResult:
        """Hard-delete an item from graph and vector backends (right-to-erasure)."""
        return await run_authed(service, ctx, lambda auth: service.delete_context(auth, id, reason))
