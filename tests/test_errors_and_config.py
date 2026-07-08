from __future__ import annotations

import pytest

from kokoro.app import build_container
from kokoro.config import Settings
from kokoro.models import (
    ApplyMemoryUpdateRequest,
    CorrectionRequest,
    ProposalDecisionInput,
    UpdateContextRequest,
)
from kokoro.stores.vector.local_backend import LocalVectorBackend


def _memory_settings(**overrides: object) -> Settings:
    base: dict[str, object] = {
        "kokoro_auth_provider": "env",
        "kokoro_store_backend": "memory",
        "pinecone_api_key": "",
        "openai_api_key": "",
        "groq_api_key": "",
    }
    base.update(overrides)
    return Settings(**base)  # type: ignore[arg-type]


@pytest.fixture()
async def container():
    return build_container(_memory_settings())


@pytest.mark.asyncio
async def test_update_missing_returns_not_found(container) -> None:
    auth = await container.service.auth()
    result = await container.service.update_context(
        auth, UpdateContextRequest(id="ghost", content="new")
    )
    assert result.ok is False
    assert result.data["error_code"] == "not_found"


@pytest.mark.asyncio
async def test_correct_missing_returns_not_found(container) -> None:
    auth = await container.service.auth()
    result = await container.service.correct_context(
        auth, CorrectionRequest(id="ghost", correction="fix")
    )
    assert result.ok is False
    assert result.data["error_code"] == "not_found"


@pytest.mark.asyncio
async def test_apply_missing_proposal_returns_not_found(container) -> None:
    auth = await container.service.auth()
    result = await container.service.apply_memory_update(
        auth,
        ApplyMemoryUpdateRequest(
            proposal_id="ghost",
            decisions=[ProposalDecisionInput(proposal_item_id="x", decision="accept")],
        ),
    )
    assert result.ok is False
    assert result.data["error_code"] == "not_found"


@pytest.mark.asyncio
async def test_non_strict_falls_back_to_local_backends() -> None:
    container = build_container(_memory_settings(kokoro_strict_providers=False))
    assert isinstance(container.hosted_vectors, LocalVectorBackend)


def test_strict_providers_fail_fast_on_missing_pinecone() -> None:
    with pytest.raises(ValueError, match="PINECONE_API_KEY"):
        build_container(_memory_settings(kokoro_strict_providers=True))


def test_production_env_fails_fast_on_missing_pinecone() -> None:
    with pytest.raises(ValueError, match="PINECONE_API_KEY"):
        build_container(_memory_settings(kokoro_env="production"))
