from __future__ import annotations

import argparse
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any, Literal, cast

from mcp.server.auth.provider import AccessToken, TokenVerifier
from mcp.server.auth.settings import AuthSettings
from mcp.server.fastmcp import FastMCP
from pydantic import AnyHttpUrl
from starlette.requests import Request
from starlette.responses import JSONResponse

from kokoro import __version__
from kokoro.app import AppContainer, build_container
from kokoro.auth import AuthError
from kokoro.config import get_settings
from kokoro.resources import definitions as resource_definitions
from kokoro.resources import prompts as prompt_definitions
from kokoro.tools import admin_tools, graph_tools, memory_tools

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
            await app_container.auth_provider.aclose()

    mcp = FastMCP(
        "Kokoro",
        instructions=KOKORO_INSTRUCTIONS,
        json_response=True,
        host="0.0.0.0",
        port=settings.port,
        lifespan=lifespan,
        **auth_kwargs,
    )
    # FastMCP does not expose a version kwarg; set it on the underlying server so the MCP
    # initialize response advertises the package version.
    mcp._mcp_server.version = __version__

    @mcp.custom_route("/healthz", methods=["GET"])  # type: ignore[untyped-decorator]
    async def healthz(_request: Request) -> JSONResponse:
        return JSONResponse({"status": "ok", "version": __version__})

    service = app_container.service
    memory_tools.register(mcp, service)
    graph_tools.register(mcp, service)
    admin_tools.register(mcp, service)
    resource_definitions.register(mcp, service)
    prompt_definitions.register(mcp, service)
    return mcp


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
