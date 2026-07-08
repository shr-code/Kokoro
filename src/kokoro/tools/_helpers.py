from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, Any, TypeVar, cast

from mcp.server.fastmcp import Context
from pydantic import BaseModel

from kokoro.models import AuthContext
from kokoro.service import KokoroService

if TYPE_CHECKING:
    FastContext = Context[Any, Any, Any]
else:
    FastContext = Context

T = TypeVar("T", bound=BaseModel)


def bearer_from_context(ctx: Any) -> str | None:
    """Best-effort extraction of the caller's bearer token from an MCP request context.

    Returns None when there is no active request (e.g. a resource read outside a request),
    in which case the auth provider decides the identity (local/env falls back to the
    configured single user).
    """
    try:
        request_context = getattr(ctx, "request_context", None)
    except (ValueError, LookupError):
        return None
    if request_context is None:
        return None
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


async def run_authed(
    service: KokoroService, ctx: Any, handler: Callable[[AuthContext], Awaitable[T]]
) -> T:
    """Authenticate the caller, enforce the rate limit, then run a service call.

    A rate-limit breach raises RateLimitError, which FastMCP surfaces as a tool error.
    """
    auth = await service.auth(bearer_from_context(ctx))
    service.check_rate_limit(auth)
    return await handler(auth)
