from __future__ import annotations

import pytest

from kokoro.app import build_container
from kokoro.auth.providers import ClerkAuthProvider
from kokoro.config import Settings
from kokoro.ingest.adapters import FileIngestionAdapter
from kokoro.models import IngestConversationRequest, KokoroMetadata, StoreContextRequest
from kokoro.ratelimit import RateLimiter, RateLimitError


def _settings(**overrides: object) -> Settings:
    base: dict[str, object] = {
        "kokoro_auth_provider": "env",
        "kokoro_store_backend": "memory",
        "pinecone_api_key": "",
        "openai_api_key": "",
        "groq_api_key": "",
    }
    base.update(overrides)
    return Settings(**base)  # type: ignore[arg-type]


def test_rate_limiter_sliding_window() -> None:
    limiter = RateLimiter(limit_per_minute=2)
    limiter.check("k")
    limiter.check("k")
    with pytest.raises(RateLimitError):
        limiter.check("k")
    # A different key has its own budget.
    limiter.check("other")


def test_rate_limiter_disabled_when_non_positive() -> None:
    limiter = RateLimiter(limit_per_minute=0)
    for _ in range(1000):
        limiter.check("k")


@pytest.mark.asyncio
async def test_service_enforces_rate_limit() -> None:
    container = build_container(_settings(rate_limit_per_minute=2))
    auth = await container.service.auth()
    container.service.check_rate_limit(auth)
    container.service.check_rate_limit(auth)
    with pytest.raises(RateLimitError):
        container.service.check_rate_limit(auth)


@pytest.mark.asyncio
async def test_store_context_rejects_oversized_content() -> None:
    container = build_container(_settings(kokoro_max_content_chars=10))
    auth = await container.service.auth()
    result = await container.service.store_context(
        auth, StoreContextRequest(content="x" * 50, metadata=KokoroMetadata(id="big"))
    )
    assert result.ok is False
    assert result.data["error_code"] == "too_large"
    assert await container.graph.get_item(auth, "big") is None


@pytest.mark.asyncio
async def test_ingest_conversation_rejects_oversized_content() -> None:
    container = build_container(_settings(kokoro_max_content_chars=10))
    auth = await container.service.auth()
    result = await container.service.ingest_conversation(
        auth, IngestConversationRequest(source="y" * 50, source_system="chat")
    )
    assert result.ok is False
    assert result.data["error_code"] == "too_large"


@pytest.mark.asyncio
async def test_file_ingestion_adapter_confines_reads(tmp_path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    inside = root / "note.txt"
    inside.write_text("hello from inside", encoding="utf-8")
    outside = tmp_path / "secret.txt"
    outside.write_text("do not read", encoding="utf-8")

    adapter = FileIngestionAdapter(str(root))
    requests = await adapter.parse(str(inside), "file")
    assert requests[0].content == "hello from inside"

    with pytest.raises(ValueError, match="KOKORO_INGEST_ROOT"):
        await adapter.parse(str(outside), "file")


@pytest.mark.asyncio
async def test_clerk_auth_caches_verification(monkeypatch) -> None:
    provider = ClerkAuthProvider(
        _settings(
            kokoro_auth_provider="clerk",
            clerk_secret_key="sk_test",
            kokoro_mcp_shared_secret="shared-secret",
            kokoro_clerk_user_id="user_1",
        )
    )
    calls = 0

    async def fake_check() -> None:
        nonlocal calls
        calls += 1

    monkeypatch.setattr(provider, "_ensure_clerk_user_exists", fake_check)
    try:
        first = await provider.authenticate("shared-secret")
        second = await provider.authenticate("shared-secret")
        assert first.user_id == "user_1"
        assert second.user_id == "user_1"
        assert calls == 1  # second call served from the verification cache
    finally:
        await provider.aclose()


def test_healthz_route() -> None:
    from starlette.testclient import TestClient

    from kokoro.server import create_mcp

    container = build_container(_settings())
    mcp = create_mcp(container)
    with TestClient(mcp.streamable_http_app()) as client:
        response = client.get("/healthz")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
