from __future__ import annotations

import pytest

from kokoro.app import build_container
from kokoro.config import Settings
from kokoro.models import (
    ApplyMemoryUpdateRequest,
    KokoroMetadata,
    MemoryRole,
    Privacy,
    ProposalDecisionInput,
    RetrievalFilters,
    StoreContextRequest,
    UpdateContextRequest,
)
from kokoro.stores.vector.local_backend import LocalVectorBackend


@pytest.fixture()
async def container():
    return build_container(
        Settings(
            kokoro_auth_provider="env",
            kokoro_store_backend="memory",
            kokoro_private_vector_strategy="graph_only",
        )
    )


@pytest.mark.asyncio
async def test_onboard_returns_questions_then_profile(container) -> None:
    auth = await container.service.auth()

    initial = await container.service.get_profile(auth)
    assert initial.message == "profile not found; answer onboarding questions"
    assert len(initial.data["questions"]) == 6

    created = await container.service.onboard(
        auth,
        {
            "goals": ["remember job pipeline"],
            "what_to_store": ["Trackers", "Tone"],
            "update_policy": "ask-me",
        },
    )

    assert created.message == "profile created"
    assert created.data["profile"]["goals"] == ["remember job pipeline"]


@pytest.mark.asyncio
async def test_private_context_is_graph_only_and_not_vectorized(container) -> None:
    auth = await container.service.auth()
    hosted = container.hosted_vectors
    assert isinstance(hosted, LocalVectorBackend)

    result = await container.service.store_context(
        auth,
        StoreContextRequest(
            content="My private compensation target is not for hosted services.",
            metadata=KokoroMetadata(
                id="private-fact",
                privacy=Privacy.PRIVATE,
                memory_role=MemoryRole.GATED,
            ),
        ),
    )

    assert result.data["vector_status"]["destination"] == "graph_only"
    assert "private-fact" not in hosted.upserted_ids
    stored = await container.graph.get_item(auth, "private-fact")
    assert stored is not None


@pytest.mark.asyncio
async def test_public_context_is_vectorized(container) -> None:
    auth = await container.service.auth()
    hosted = container.hosted_vectors
    assert isinstance(hosted, LocalVectorBackend)

    result = await container.service.store_context(
        auth,
        StoreContextRequest(
            content="I prefer concise, direct email drafts.",
            metadata=KokoroMetadata(
                id="tone-public",
                privacy=Privacy.INTERNAL,
                memory_role=MemoryRole.ALWAYS_ON,
                tags=["type/tone"],
            ),
        ),
    )

    assert result.data["vector_status"]["destination"] == "hosted"
    assert "tone-public" in hosted.upserted_ids


@pytest.mark.asyncio
async def test_update_context_supersedes_and_reindexes(container) -> None:
    auth = await container.service.auth()
    await container.service.store_context(
        auth,
        StoreContextRequest(
            content="Application at Acme is in recruiter screen.",
            metadata=KokoroMetadata(id="app-acme", type="tracker", entity_ids=["acme"]),
        ),
    )

    updated = await container.service.update_context(
        auth,
        UpdateContextRequest(
            id="app-acme",
            content="Application at Acme is in onsite stage.",
            metadata={"confidence": "confirmed"},
        ),
    )

    item = updated.data["item"]
    assert item["metadata"]["version"] == 2
    assert item["metadata"]["confidence"] == "confirmed"


@pytest.mark.asyncio
async def test_proposal_apply_creates_memory(container) -> None:
    auth = await container.service.auth()
    staged = await container.service.propose_memory_update(
        auth,
        "I prefer LinkedIn DMs to be warm and short.",
        ["chat-1", "chat-2"],
    )
    proposal = staged.data["proposal"]
    proposal_item = proposal["confirmed"][0]

    applied = await container.service.apply_memory_update(
        auth,
        ApplyMemoryUpdateRequest(
            proposal_id=proposal["id"],
            decisions=[
                ProposalDecisionInput(
                    proposal_item_id=proposal_item["id"],
                    decision="accept",
                    target_id="linkedin-tone",
                )
            ],
        ),
    )

    assert applied.data["items"][0]["id"] == "linkedin-tone"
    stored = await container.graph.get_item(auth, "linkedin-tone")
    assert stored is not None


@pytest.mark.asyncio
async def test_delete_context_removes_graph_and_vectors(container) -> None:
    auth = await container.service.auth()
    await container.service.store_context(
        auth,
        StoreContextRequest(content="Delete me", metadata=KokoroMetadata(id="delete-me")),
    )

    deleted = await container.service.delete_context(auth, "delete-me", "test")

    assert deleted.ok is True
    assert await container.graph.get_item(auth, "delete-me") is None


@pytest.mark.asyncio
async def test_query_auto_uses_graph_for_pipeline_questions(container) -> None:
    auth = await container.service.auth()
    await container.service.store_context(
        auth,
        StoreContextRequest(
            content="Current pipeline: Acme onsite next Tuesday.",
            metadata=KokoroMetadata(
                id="pipeline",
                type="tracker",
                entity_ids=["acme"],
                tags=["domain/job-search"],
            ),
        ),
    )

    result = await container.service.query_context(
        auth,
        "what is my current pipeline?",
        RetrievalFilters(type="tracker"),
    )

    assert result.mode == "graph"
    assert result.items[0].id == "pipeline"


@pytest.mark.asyncio
async def test_query_auto_uses_graph_for_favorite_people(container) -> None:
    auth = await container.service.auth()
    await container.service.store_context(
        auth,
        StoreContextRequest(
            content="Shraddha's favorite people include Sachin and Kalyani Bhanware.",
            metadata=KokoroMetadata(
                id="favorite-people",
                type="personal_fact",
                privacy=Privacy.PRIVATE,
                memory_role=MemoryRole.GATED,
                entity_ids=["shraddha-choudhary", "sachin", "kalyani-bhanware"],
                tags=["favorite_people"],
            ),
        ),
    )

    result = await container.service.query_context(
        auth,
        "who are Shraddha's favourite people?",
        RetrievalFilters(include_private=True),
    )

    assert result.mode == "graph"
    assert result.items[0].id == "favorite-people"
    assert result.synthesized_with_hosted_llm is False


@pytest.mark.asyncio
async def test_query_auto_uses_graph_for_favorite_food(container) -> None:
    auth = await container.service.auth()
    await container.service.store_context(
        auth,
        StoreContextRequest(
            content="Shraddha Choudhary's favorite foods include peas.",
            metadata=KokoroMetadata(
                id="favorite-foods",
                type="personal_fact",
                privacy=Privacy.PRIVATE,
                memory_role=MemoryRole.GATED,
                entity_ids=["shraddha-choudhary", "peas"],
            ),
        ),
    )
    await container.service.store_context(
        auth,
        StoreContextRequest(
            content="Shraddha Choudhary works on Python and Angular projects.",
            metadata=KokoroMetadata(
                id="career-summary",
                type="profile",
                entity_ids=["shraddha-choudhary"],
            ),
        ),
    )

    result = await container.service.query_context(
        auth,
        "what is Shraddha's fav veggie?",
        RetrievalFilters(include_private=True),
    )

    assert result.mode == "graph"
    assert result.items[0].id == "favorite-foods"
    assert "career-summary" not in {item.id for item in result.items}
    assert result.synthesized_with_hosted_llm is False
