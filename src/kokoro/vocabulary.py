"""Generic vocabulary defaults + a small TTL cache for per-user vocabulary.

The engine used to hardcode personal names and topics (e.g. specific people, foods,
plants, hobbies). That personal data now lives in ``Profile.vocabulary`` and is seeded
through onboarding. This module keeps only *generic*, non-personal defaults
(relationship/tracker/pipeline/status and preference terms) and unions them with the
caller's profile vocabulary. No personal names or topics appear here.
"""

from __future__ import annotations

from time import monotonic

from kokoro.models import AuthContext, ProfileVocabulary
from kokoro.stores import GraphStore

# Structural + preference query terms that route a question to the graph. Generic only.
DEFAULT_GRAPH_QUERY_MARKERS: list[str] = [
    "relationship",
    "related",
    "depends",
    "dependency",
    "current status",
    "pipeline",
    "next action",
    "who is",
    "people",
    "person",
    "family",
    "sister",
    "brother",
    "favorite",
    "favourite",
    "fav",
    "prefer",
    "prefers",
    "preference",
    "like",
    "likes",
    "love",
    "loves",
    "enjoy",
    "enjoys",
    "hobby",
    "hobbies",
    "activity",
    "activities",
    "wishlist",
    "wish",
    "dream",
    "gift",
    "travel",
    "interview",
    "application",
    "recruiter",
    "offer",
    "joining date",
    "at company",
]

# Generic preference/relationship terms that may broaden a query to private scope (Phase 3
# gates whether this broadening is allowed). No personal names or topics.
DEFAULT_PRIVATE_QUERY_MARKERS: list[str] = [
    "favorite",
    "favourite",
    "fav",
    "like",
    "likes",
    "love",
    "loves",
    "enjoy",
    "enjoys",
    "prefer",
    "preference",
    "hobby",
    "hobbies",
    "activity",
    "activities",
    "wishlist",
    "wish",
    "dream",
    "gift",
    "people",
    "person",
    "relationship",
]

# Generic preference synonym groups. Personal topic synonyms (foods, plants, hobbies) are
# seeded per-user through the profile instead.
DEFAULT_SYNONYM_GROUPS: list[list[str]] = [
    ["fav", "favorite", "favourite"],
    ["prefer", "prefers", "preferred", "preference", "likes", "like"],
    ["love", "loves", "like", "likes", "enjoy", "enjoys", "preference"],
    ["hobby", "hobbies", "activity", "activities", "preference"],
]


def graph_query_markers(vocabulary: ProfileVocabulary) -> list[str]:
    return [*DEFAULT_GRAPH_QUERY_MARKERS, *vocabulary.graph_query_markers]


def private_query_markers(vocabulary: ProfileVocabulary) -> list[str]:
    return [*DEFAULT_PRIVATE_QUERY_MARKERS, *vocabulary.private_query_markers]


def build_synonym_index(vocabulary: ProfileVocabulary) -> dict[str, set[str]]:
    """Map each token to the union of every synonym group that contains it."""
    index: dict[str, set[str]] = {}
    for group in [*DEFAULT_SYNONYM_GROUPS, *vocabulary.synonym_groups]:
        members = {token.lower() for token in group}
        for token in members:
            index.setdefault(token, set()).update(members)
    return index


class VocabularyCache:
    """Loads a caller's ``ProfileVocabulary`` with a short TTL to avoid a graph read per call."""

    def __init__(self, graph: GraphStore, ttl_seconds: float = 30.0) -> None:
        self._graph = graph
        self._ttl = ttl_seconds
        self._cache: dict[tuple[str, str], tuple[float, ProfileVocabulary]] = {}

    async def get(self, auth: AuthContext) -> ProfileVocabulary:
        scope = (auth.tenant_id, auth.user_id)
        now = monotonic()
        cached = self._cache.get(scope)
        if cached is not None and now - cached[0] < self._ttl:
            return cached[1]
        profile = await self._graph.get_profile(auth)
        vocabulary = profile.vocabulary if profile is not None else ProfileVocabulary()
        self._cache[scope] = (now, vocabulary)
        return vocabulary

    def invalidate(self, auth: AuthContext) -> None:
        self._cache.pop((auth.tenant_id, auth.user_id), None)
