from __future__ import annotations

from typing import Any

import pytest

from kokoro.auth.providers import AuthError, ClerkAuthProvider
from kokoro.config import Settings


class FakeResponse:
    def __init__(self, status_code: int) -> None:
        self.status_code = status_code


class FakeAsyncClient:
    status_code = 200
    requests: list[tuple[str, dict[str, str]]] = []

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        del args, kwargs

    async def __aenter__(self) -> FakeAsyncClient:
        return self

    async def __aexit__(self, *args: Any) -> None:
        del args

    async def get(self, url: str, headers: dict[str, str]) -> FakeResponse:
        self.requests.append((url, headers))
        return FakeResponse(self.status_code)


def _settings(**overrides: Any) -> Settings:
    values = {
        "clerk_secret_key": "sk_test_secret",
        "kokoro_mcp_shared_secret": "shared-secret",
        "kokoro_clerk_user_id": "user_123",
        "kokoro_clerk_tenant_id": "tenant_123",
        "clerk_api_base_url": "https://api.clerk.test/v1",
    }
    values.update(overrides)
    return Settings(**values)


def _provider(monkeypatch: pytest.MonkeyPatch, status_code: int = 200) -> ClerkAuthProvider:
    FakeAsyncClient.status_code = status_code
    FakeAsyncClient.requests = []
    monkeypatch.setattr("kokoro.auth.providers.httpx.AsyncClient", FakeAsyncClient)
    return ClerkAuthProvider(_settings())


def test_clerk_auth_requires_config() -> None:
    with pytest.raises(ValueError, match="CLERK_SECRET_KEY"):
        ClerkAuthProvider(_settings(clerk_secret_key=None))
    with pytest.raises(ValueError, match="KOKORO_MCP_SHARED_SECRET"):
        ClerkAuthProvider(_settings(kokoro_mcp_shared_secret=None))
    with pytest.raises(ValueError, match="KOKORO_CLERK_USER_ID"):
        ClerkAuthProvider(_settings(kokoro_clerk_user_id=None))


@pytest.mark.asyncio
async def test_clerk_auth_rejects_missing_bearer_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = _provider(monkeypatch)

    with pytest.raises(AuthError, match="Missing bearer token"):
        await provider.authenticate(None)


@pytest.mark.asyncio
async def test_clerk_auth_rejects_wrong_shared_secret(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = _provider(monkeypatch)

    with pytest.raises(AuthError, match="Invalid bearer token"):
        await provider.authenticate("Bearer wrong-secret")


@pytest.mark.asyncio
async def test_clerk_auth_accepts_shared_secret(monkeypatch: pytest.MonkeyPatch) -> None:
    provider = _provider(monkeypatch)

    auth = await provider.authenticate("Bearer shared-secret")

    assert auth.user_id == "user_123"
    assert auth.tenant_id == "tenant_123"
    assert auth.roles == ["admin"]
    assert auth.scopes == ["kokoro", "kokoro:read", "kokoro:write"]
    assert auth.clearance == "sensitive"
    assert FakeAsyncClient.requests == [
        (
            "https://api.clerk.test/v1/users/user_123",
            {"Authorization": "Bearer sk_test_secret"},
        )
    ]


@pytest.mark.asyncio
async def test_clerk_auth_uses_user_id_as_default_tenant(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    FakeAsyncClient.status_code = 200
    FakeAsyncClient.requests = []
    monkeypatch.setattr("kokoro.auth.providers.httpx.AsyncClient", FakeAsyncClient)
    provider = ClerkAuthProvider(_settings(kokoro_clerk_tenant_id=None))

    auth = await provider.authenticate("Bearer shared-secret")

    assert auth.tenant_id == "user_123"


@pytest.mark.asyncio
async def test_clerk_auth_rejects_clerk_backend_api_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = _provider(monkeypatch, status_code=404)

    with pytest.raises(AuthError, match="Unable to validate Clerk user"):
        await provider.authenticate("Bearer shared-secret")
