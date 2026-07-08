from __future__ import annotations

from typing import Any

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations

from kokoro.models import ApplyMemoryUpdateRequest, ToolResult
from kokoro.service import KokoroService
from kokoro.tools._helpers import FastContext, run_authed

_READ_ONLY = ToolAnnotations(readOnlyHint=True)


def register(mcp: FastMCP, service: KokoroService) -> None:
    @mcp.tool(annotations=_READ_ONLY)
    async def get_entity(ctx: FastContext, entity_id: str) -> ToolResult:
        """Return one canonical entity with its facts and relationships."""
        return await run_authed(service, ctx, lambda auth: service.get_entity(auth, entity_id))

    @mcp.tool(annotations=_READ_ONLY)
    async def get_related(ctx: FastContext, entity_id: str, depth: int = 1) -> ToolResult:
        """Return relationship triples near an entity, up to the given traversal depth."""
        return await run_authed(
            service, ctx, lambda auth: service.get_related(auth, entity_id, depth)
        )

    @mcp.tool()
    async def propose_memory_update(
        ctx: FastContext,
        summary: str,
        evidence_refs: list[str] | None = None,
    ) -> ToolResult:
        """Stage a source-backed memory proposal without writing canonical memory."""
        return await run_authed(
            service,
            ctx,
            lambda auth: service.propose_memory_update(auth, summary, evidence_refs or []),
        )

    @mcp.tool()
    async def apply_memory_update(
        ctx: FastContext,
        proposal_id: str,
        decisions: list[dict[str, Any]],
    ) -> ToolResult:
        """Apply accept/reject/keep-both decisions to a staged proposal."""
        return await run_authed(
            service,
            ctx,
            lambda auth: service.apply_memory_update(
                auth, ApplyMemoryUpdateRequest(proposal_id=proposal_id, decisions=decisions)
            ),
        )
