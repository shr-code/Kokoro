from __future__ import annotations

import json
from typing import Any

from mcp.server.fastmcp import FastMCP

from kokoro.models import AgentName, AuthContext, Confidence, RetrievalFilters
from kokoro.service import KokoroService
from kokoro.tools._helpers import bearer_from_context

_MIME = "application/json"


def register(mcp: FastMCP, service: KokoroService) -> None:
    async def _auth() -> AuthContext:
        try:
            ctx: Any = mcp.get_context()
        except Exception:
            ctx = None
        return await service.auth(bearer_from_context(ctx))

    def _json(payload: Any) -> str:
        return json.dumps(payload, default=str)

    @mcp.resource("kokoro://profile/universal", mime_type=_MIME)
    async def profile_resource() -> str:
        result = await service.get_profile(await _auth())
        return _json(result.model_dump(mode="json"))

    @mcp.resource("kokoro://memory/confirmed", mime_type=_MIME)
    async def confirmed_resource() -> str:
        auth = await _auth()
        result = await service.search_memory(
            auth, None, RetrievalFilters(confidence=Confidence.CONFIRMED)
        )
        return _json(result.model_dump(mode="json"))

    @mcp.resource("kokoro://memory/unresolved", mime_type=_MIME)
    async def unresolved_resource() -> str:
        auth = await _auth()
        result = await service.search_memory(
            auth, None, RetrievalFilters(confidence=Confidence.UNRESOLVED)
        )
        return _json(result.model_dump(mode="json"))

    @mcp.resource("kokoro://graph/relationships", mime_type=_MIME)
    async def relationships_resource() -> str:
        auth = await _auth()
        result = await service.search_memory(auth, None, RetrievalFilters(type="tracker"))
        return _json(result.model_dump(mode="json"))

    @mcp.resource("kokoro://context/bootstrap", mime_type=_MIME)
    async def bootstrap_resource() -> str:
        result = await service.export_context_pack(await _auth(), AgentName.GENERIC)
        return _json(result.model_dump(mode="json"))
