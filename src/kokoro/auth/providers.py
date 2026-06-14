from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import Any

import jwt
from jwt import PyJWKClient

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
        if not settings.clerk_issuer:
            raise ValueError("CLERK_ISSUER is required for Clerk auth")
        jwks_url = (
            settings.clerk_jwks_url or f"{settings.clerk_issuer.rstrip('/')}/.well-known/jwks.json"
        )
        self._issuer = settings.clerk_issuer
        self._audience = settings.clerk_audience
        self._authorized_parties = settings.authorized_parties
        self._jwks_client = PyJWKClient(jwks_url)

    async def authenticate(self, bearer_token: str | None) -> AuthContext:
        if not bearer_token:
            raise AuthError("Missing bearer token")
        token = bearer_token.removeprefix("Bearer ").strip()
        try:
            signing_key = self._jwks_client.get_signing_key_from_jwt(token)
            decoded: dict[str, Any] = jwt.decode(
                token,
                signing_key.key,
                algorithms=["RS256", "RS512", "ES256"],
                issuer=self._issuer,
                audience=self._audience,
                options={"verify_aud": self._audience is not None},
            )
        except jwt.PyJWTError as exc:
            raise AuthError("Invalid Clerk token") from exc

        if decoded.get("exp") and int(decoded["exp"]) < int(time.time()):
            raise AuthError("Expired Clerk token")

        azp = decoded.get("azp")
        if self._authorized_parties and azp and azp not in self._authorized_parties:
            raise AuthError("Token authorized party is not allowed")

        if decoded.get("sts") == "pending":
            raise AuthError("Clerk organization status is pending")

        user_id = decoded.get("sub")
        if not user_id:
            raise AuthError("Clerk token is missing sub")

        tenant_id = decoded.get("org_id") or decoded.get("o", {}).get("id") or user_id
        roles = _coerce_claim_list(decoded.get("roles") or decoded.get("org_role"))
        scopes = _coerce_claim_list(decoded.get("scope") or decoded.get("scopes"))
        clearance = Privacy.SENSITIVE if "admin" in roles else Privacy.INTERNAL
        return AuthContext(
            user_id=str(user_id),
            tenant_id=str(tenant_id),
            roles=roles,
            scopes=scopes,
            clearance=clearance,
            token_id=decoded.get("sid") or decoded.get("jti"),
            expires_at=decoded.get("exp"),
        )


def _coerce_claim_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [part for part in value.replace(",", " ").split() if part]
    return [str(part) for part in value]
