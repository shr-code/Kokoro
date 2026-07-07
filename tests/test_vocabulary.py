from __future__ import annotations

import pytest

from kokoro.app import build_container
from kokoro.config import Settings
from kokoro.models import (
    KokoroMetadata,
    MemoryRole,
    Privacy,
    ProfileVocabulary,
    RetrievalFilters,
    StoreContextRequest,
)
from kokoro.service import normalize_metadata
from kokoro.vocabulary import (
    DEFAULT_GRAPH_QUERY_MARKERS,
    VocabularyCache,
    build_synonym_index,
    graph_query_markers,
    private_query_markers,
)
from tests.conftest import personal_vocabulary, seed_personal_vocabulary


def test_build_synonym_index_unions_defaults_and_profile() -> None:
    vocabulary = ProfileVocabulary(synonym_groups=[["veggie", "food", "foods"]])
    index = build_synonym_index(vocabulary)
    # Default group (fav/favorite/favourite) still present.
    assert index["fav"] == {"fav", "favorite", "favourite"}
    # Profile-provided group is merged.
    assert "food" in index["veggie"]
    assert "veggie" in index["food"]


def test_markers_union_defaults() -> None:
    vocabulary = ProfileVocabulary(
        graph_query_markers=["custommarker"], private_query_markers=["privterm"]
    )
    graph_markers = graph_query_markers(vocabulary)
    assert "custommarker" in graph_markers
    assert set(DEFAULT_GRAPH_QUERY_MARKERS).issubset(set(graph_markers))
    assert "privterm" in private_query_markers(vocabulary)


def test_normalize_metadata_applies_entity_aliases_and_tag_rules() -> None:
    metadata = normalize_metadata(
        "Shraddha loves succulents.",
        KokoroMetadata(id="m1"),
        personal_vocabulary(),
    )
    assert "shraddha" in metadata.entity_ids
    assert "succulents" in metadata.tags
    assert "preference" in metadata.tags  # generic love/like cue


def test_normalize_metadata_without_vocabulary_is_generic_only() -> None:
    metadata = normalize_metadata(
        "Shraddha loves succulents.",
        KokoroMetadata(id="m1"),
        ProfileVocabulary(),
    )
    assert metadata.entity_ids == []  # no personal aliases seeded
    assert "preference" in metadata.tags  # generic cue still fires


@pytest.mark.asyncio
async def test_vocabulary_cache_invalidation() -> None:
    container = build_container(
        Settings(
            kokoro_auth_provider="env",
            kokoro_store_backend="memory",
            pinecone_api_key="",
            openai_api_key="",
            groq_api_key="",
        )
    )
    auth = await container.service.auth()
    cache = VocabularyCache(container.graph, ttl_seconds=300.0)

    first = await cache.get(auth)
    assert first.entity_aliases == {}

    await seed_personal_vocabulary(container.service, auth)
    # Still cached (TTL not elapsed) until invalidated.
    assert (await cache.get(auth)).entity_aliases == {}
    cache.invalidate(auth)
    assert "shraddha" in (await cache.get(auth)).entity_aliases


@pytest.mark.asyncio
async def test_seeded_synonyms_drive_graph_match() -> None:
    """A query term matches a stored item only through a profile-seeded synonym group."""
    container = build_container(
        Settings(
            kokoro_auth_provider="env",
            kokoro_store_backend="memory",
            pinecone_api_key="",
            openai_api_key="",
            groq_api_key="",
        )
    )
    auth = await container.service.auth()
    await seed_personal_vocabulary(container.service, auth)

    await container.service.store_context(
        auth,
        StoreContextRequest(
            content="The family keeps peas and beans as staple foods.",
            metadata=KokoroMetadata(
                id="veg-item",
                type="tracker",
                privacy=Privacy.INTERNAL,
                memory_role=MemoryRole.RETRIEVABLE,
            ),
        ),
    )

    # "veggie" only matches "foods" via the seeded [food, foods, veggie, ...] synonym group;
    # "family" routes the query to graph mode.
    result = await container.service.query_context(
        auth, "which veggie does the family keep?", RetrievalFilters()
    )
    assert result.mode == "graph"
    assert result.items[0].id == "veg-item"
