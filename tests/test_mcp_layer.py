from __future__ import annotations

import json

import pytest

from kokoro import __version__
from kokoro.app import build_container
from kokoro.config import Settings
from kokoro.models import AgentName
from kokoro.server import create_mcp


def _mcp():
    container = build_container(
        Settings(
            kokoro_auth_provider="env",
            kokoro_store_backend="memory",
            pinecone_api_key="",
            openai_api_key="",
            groq_api_key="",
        )
    )
    return create_mcp(container), container


@pytest.mark.asyncio
async def test_tools_registered_with_annotations_and_schemas() -> None:
    mcp, _ = _mcp()
    tools = await mcp.list_tools()
    by_name = {t.name: t for t in tools}

    assert len(tools) == 17
    # Every tool publishes a structured output schema (typed Pydantic returns).
    assert all(t.outputSchema for t in tools)

    read_only = {
        "ping",
        "get_profile",
        "query_context",
        "search_memory",
        "list_memory",
        "get_entity",
        "get_related",
        "export_context_pack",
    }
    for name in read_only:
        assert by_name[name].annotations is not None
        assert by_name[name].annotations.readOnlyHint is True

    assert by_name["delete_context"].annotations.destructiveHint is True
    assert by_name["delete_context"].annotations.idempotentHint is True
    assert by_name["reindex_vectors"].annotations.destructiveHint is True
    assert by_name["update_context"].annotations.idempotentHint is True


@pytest.mark.asyncio
async def test_resources_and_prompts_registered() -> None:
    mcp, _ = _mcp()
    resources = {str(r.uri) for r in await mcp.list_resources()}
    assert resources == {
        "kokoro://profile/universal",
        "kokoro://memory/confirmed",
        "kokoro://memory/unresolved",
        "kokoro://graph/relationships",
        "kokoro://context/bootstrap",
    }
    prompts = {p.name for p in await mcp.list_prompts()}
    assert prompts == {"remember", "recall", "onboarding-interview", "review-proposals"}


@pytest.mark.asyncio
async def test_bootstrap_resource_returns_parseable_json() -> None:
    mcp, _ = _mcp()
    contents = list(await mcp.read_resource("kokoro://context/bootstrap"))
    assert contents
    entry = contents[0]
    assert entry.mime_type == "application/json"
    payload = json.loads(entry.content)
    assert "data" in payload
    assert "context_pack" in payload["data"]


@pytest.mark.asyncio
async def test_server_advertises_package_version() -> None:
    mcp, _ = _mcp()
    assert mcp._mcp_server.version == __version__


@pytest.mark.asyncio
async def test_export_context_pack_uses_agent_name() -> None:
    _, container = _mcp()
    auth = await container.service.auth()
    result = await container.service.export_context_pack(auth, AgentName.CLAUDE_CODE)
    assert result.data["agent"] == "claude-code"
    assert "claude-code" in result.data["context_pack"]
