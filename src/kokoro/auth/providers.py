from __future__ import annotations

import hmac
from abc import ABC, abstractmethod

import httpx

from kokoro.config import Settings
from kokoro.models import AuthContext, Privacy


class AuthError(Exception):
    """Raised when authentication or authorization fails."""


class AuthProvider(ABC):
    @abstractmethod
    async def authenticate(self, bearer_token: str | None) -> AuthContext:
        """Validate credentials and return tenant-scoped identity."""


class EnvAuthProvider(AuthProvider):
    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    async def authenticate(self, bearer_token: str | None = None) -> AuthContext:
        del bearer_token
        return AuthContext(
            user_id=self._settings.kokoro_local_user_id,
            tenant_id=self._settings.kokoro_local_tenant_id,
            roles=["local"],
            scopes=["kokoro:read", "kokoro:write"],
            clearance=Privacy.SENSITIVE,
        )


class ClerkAuthProvider(AuthProvider):
    def __init__(self, settings: Settings) -> None:
        if not settings.clerk_secret_key:
            raise ValueError("CLERK_SECRET_KEY is required for Clerk auth")
        if not settings.kokoro_mcp_shared_secret:
            raise ValueError("KOKORO_MCP_SHARED_SECRET is required for Clerk auth")
        if not settings.kokoro_clerk_user_id:
            raise ValueError("KOKORO_CLERK_USER_ID is required for Clerk auth")
        self._clerk_secret_key = settings.clerk_secret_key
        self._shared_secret = settings.kokoro_mcp_shared_secret
        self._user_id = settings.kokoro_clerk_user_id
        self._tenant_id = settings.kokoro_clerk_tenant_id or settings.kokoro_clerk_user_id
        self._api_base_url = settings.clerk_api_base_url.rstrip("/")
        self._clearance = settings.kokoro_clerk_clearance

    async def authenticate(self, bearer_token: str | None) -> AuthContext:
        token = _extract_bearer_token(bearer_token)
        if not hmac.compare_digest(token, self._shared_secret):
            raise AuthError("Invalid bearer token")
        await self._ensure_clerk_user_exists()
        return AuthContext(
            user_id=self._user_id,
            tenant_id=self._tenant_id,
            roles=["admin"],
            scopes=["kokoro", "kokoro:read", "kokoro:write"],
            clearance=self._clearance,
        )

    async def _ensure_clerk_user_exists(self) -> None:
        url = f"{self._api_base_url}/users/{self._user_id}"
        headers = {"Authorization": f"Bearer {self._clerk_secret_key}"}
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                response = await client.get(url, headers=headers)
        except httpx.HTTPError as exc:
            raise AuthError("Unable to validate Clerk user") from exc

        if not 200 <= response.status_code < 300:
            raise AuthError("Unable to validate Clerk user")


def _extract_bearer_token(bearer_token: str | None) -> str:
    if not bearer_token:
        raise AuthError("Missing bearer token")
    token = bearer_token.removeprefix("Bearer ").strip()
    if not token:
        raise AuthError("Missing bearer token")
    return token
