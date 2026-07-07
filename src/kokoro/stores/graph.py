from __future__ import annotations

from abc import ABC, abstractmethod
from copy import deepcopy
from datetime import UTC, datetime
from uuid import uuid4

from kokoro.models import (
    ApplyMemoryUpdateRequest,
    AuthContext,
    Category,
    Confidence,
    Entity,
    MemoryItem,
    MemoryProposal,
    MemoryRole,
    OnboardingAnswers,
    Privacy,
    Profile,
    ProposalDecision,
    ProposalItem,
    RelationshipTriple,
    RetrievalFilters,
    VersionStatus,
)


class GraphStore(ABC):
    async def initialize(self) -> None:
        """Optional startup hook (e.g. create constraints). No-op by default."""
        return None

    async def close(self) -> None:
        """Optional shutdown hook (e.g. close a driver). No-op by default."""
        return None

    @abstractmethod
    async def get_profile(self, auth: AuthContext) -> Profile | None: ...

    @abstractmethod
    async def save_profile(self, auth: AuthContext, answers: OnboardingAnswers) -> Profile: ...

    @abstractmethod
    async def upsert_item(self, auth: AuthContext, item: MemoryItem) -> MemoryItem: ...

    @abstractmethod
    async def update_item(
        self,
        auth: AuthContext,
        item_id: str,
        content: str,
        metadata_patch: dict[str, object] | None,
    ) -> MemoryItem: ...

    @abstractmethod
    async def get_item(self, auth: AuthContext, item_id: str) -> MemoryItem | None: ...

    @abstractmethod
    async def delete_item(self, auth: AuthContext, item_id: str) -> bool: ...

    @abstractmethod
    async def search_items(
        self, auth: AuthContext, query: str | None, filters: RetrievalFilters
    ) -> list[MemoryItem]: ...

    @abstractmethod
    async def list_items(
        self, auth: AuthContext, query: str | None, filters: RetrievalFilters
    ) -> tuple[list[MemoryItem], int]: ...

    @abstractmethod
    async def get_entity(self, auth: AuthContext, entity_id: str) -> Entity | None: ...

    @abstractmethod
    async def get_related(
        self, auth: AuthContext, entity_id: str, depth: int
    ) -> list[RelationshipTriple]: ...

    @abstractmethod
    async def add_relationships(
        self, auth: AuthContext, triples: list[RelationshipTriple]
    ) -> None: ...

    @abstractmethod
    async def store_proposal(
        self,
        auth: AuthContext,
        proposal: MemoryProposal,
    ) -> MemoryProposal: ...

    @abstractmethod
    async def get_proposal(self, auth: AuthContext, proposal_id: str) -> MemoryProposal | None: ...

    @abstractmethod
    async def apply_proposal(
        self, auth: AuthContext, request: ApplyMemoryUpdateRequest
    ) -> list[MemoryItem]: ...


class InMemoryGraphStore(GraphStore):
    def __init__(self) -> None:
        self._profiles: dict[tuple[str, str], Profile] = {}
        self._items: dict[tuple[str, str], dict[str, MemoryItem]] = {}
        self._history: dict[tuple[str, str], dict[str, list[MemoryItem]]] = {}
        self._entities: dict[tuple[str, str], dict[str, Entity]] = {}
        self._relationships: dict[tuple[str, str], list[RelationshipTriple]] = {}
        self._proposals: dict[tuple[str, str], dict[str, MemoryProposal]] = {}

    async def get_profile(self, auth: AuthContext) -> Profile | None:
        return deepcopy(self._profiles.get(_scope(auth)))

    async def save_profile(self, auth: AuthContext, answers: OnboardingAnswers) -> Profile:
        profile = build_profile_from_answers(answers)
        self._profiles[_scope(auth)] = profile
        return deepcopy(profile)

    async def upsert_item(self, auth: AuthContext, item: MemoryItem) -> MemoryItem:
        scoped_items = self._items.setdefault(_scope(auth), {})
        scoped_history = self._history.setdefault(_scope(auth), {})
        current = scoped_items.get(item.id)
        prepared = prepare_upsert(current, item)
        if prepared is None:
            assert current is not None
            return deepcopy(current)
        item = prepared
        scoped_items[item.id] = deepcopy(item)
        scoped_history.setdefault(item.id, [])
        if not scoped_history[item.id] or scoped_history[item.id][-1] != item:
            scoped_history[item.id].append(deepcopy(item))
        await self._index_entities(auth, item)
        return deepcopy(item)

    async def update_item(
        self,
        auth: AuthContext,
        item_id: str,
        content: str,
        metadata_patch: dict[str, object] | None,
    ) -> MemoryItem:
        current = await self.get_item(auth, item_id)
        if current is None:
            raise KeyError(item_id)
        superseded, new_item = build_updated_item(current, content, metadata_patch)
        history = self._history.setdefault(_scope(auth), {}).setdefault(item_id, [])
        history.append(superseded)
        self._items.setdefault(_scope(auth), {})[item_id] = deepcopy(new_item)
        history.append(deepcopy(new_item))
        await self._index_entities(auth, new_item)
        return deepcopy(new_item)

    async def get_item(self, auth: AuthContext, item_id: str) -> MemoryItem | None:
        return deepcopy(self._items.get(_scope(auth), {}).get(item_id))

    async def delete_item(self, auth: AuthContext, item_id: str) -> bool:
        deleted = self._items.get(_scope(auth), {}).pop(item_id, None) is not None
        self._history.get(_scope(auth), {}).pop(item_id, None)
        for entity in self._entities.get(_scope(auth), {}).values():
            entity.facts = [fact for fact in entity.facts if fact.id != item_id]
        self._relationships[_scope(auth)] = [
            triple
            for triple in self._relationships.get(_scope(auth), [])
            if triple.source_id != item_id and triple.target_id != item_id
        ]
        return deleted

    async def search_items(
        self, auth: AuthContext, query: str | None, filters: RetrievalFilters
    ) -> list[MemoryItem]:
        items, _total = await self.list_items(auth, query, filters)
        return items

    async def list_items(
        self, auth: AuthContext, query: str | None, filters: RetrievalFilters
    ) -> tuple[list[MemoryItem], int]:
        results: list[MemoryItem] = []
        for item in self._items.get(_scope(auth), {}).values():
            if not _matches_filters(item, filters):
                continue
            if query and not _query_matches_item(query, item):
                continue
            results.append(deepcopy(item))
        results.sort(
            key=lambda item: (
                _query_score(query, item),
                item.metadata.updated,
                item.metadata.reinforcement_score,
            ),
            reverse=True,
        )
        results = _trim_by_query_score(query, results)
        total = len(results)
        start = filters.offset
        end = start + filters.limit
        return results[start:end], total

    async def get_entity(self, auth: AuthContext, entity_id: str) -> Entity | None:
        return deepcopy(self._entities.get(_scope(auth), {}).get(entity_id))

    async def get_related(
        self, auth: AuthContext, entity_id: str, depth: int
    ) -> list[RelationshipTriple]:
        depth = max(1, min(depth, 4))
        triples = self._relationships.get(_scope(auth), [])
        frontier = {entity_id}
        seen: set[tuple[str, str, str]] = set()
        results: list[RelationshipTriple] = []
        for _ in range(depth):
            next_frontier: set[str] = set()
            for triple in triples:
                key = (triple.source_id, triple.relationship, triple.target_id)
                if key in seen:
                    continue
                if triple.source_id in frontier or triple.target_id in frontier:
                    seen.add(key)
                    results.append(deepcopy(triple))
                    next_frontier.add(triple.source_id)
                    next_frontier.add(triple.target_id)
            frontier = next_frontier
        return results

    async def add_relationships(self, auth: AuthContext, triples: list[RelationshipTriple]) -> None:
        scoped = self._relationships.setdefault(_scope(auth), [])
        existing = {(t.source_id, t.relationship, t.target_id) for t in scoped}
        for triple in triples:
            key = (triple.source_id, triple.relationship, triple.target_id)
            if key not in existing:
                scoped.append(deepcopy(triple))
                existing.add(key)

    async def store_proposal(self, auth: AuthContext, proposal: MemoryProposal) -> MemoryProposal:
        self._proposals.setdefault(_scope(auth), {})[proposal.id] = deepcopy(proposal)
        return deepcopy(proposal)

    async def get_proposal(self, auth: AuthContext, proposal_id: str) -> MemoryProposal | None:
        return deepcopy(self._proposals.get(_scope(auth), {}).get(proposal_id))

    async def apply_proposal(
        self, auth: AuthContext, request: ApplyMemoryUpdateRequest
    ) -> list[MemoryItem]:
        proposal = await self.get_proposal(auth, request.proposal_id)
        if not proposal:
            raise KeyError(request.proposal_id)
        created: list[MemoryItem] = []
        for new_item in items_from_apply_request(proposal, request):
            created.append(await self.upsert_item(auth, new_item))
        return created

    async def _index_entities(self, auth: AuthContext, item: MemoryItem) -> None:
        scoped_entities = self._entities.setdefault(_scope(auth), {})
        for entity_id in item.metadata.entity_ids:
            entity = scoped_entities.get(entity_id) or Entity(id=entity_id, name=entity_id)
            entity.facts = [fact for fact in entity.facts if fact.id != item.id]
            entity.facts.append(deepcopy(item))
            entity.source_refs = sorted(set(entity.source_refs + item.metadata.source_refs))
            entity.confidence = item.metadata.confidence
            entity.privacy = item.metadata.privacy
            scoped_entities[entity_id] = entity


def _scope(auth: AuthContext) -> tuple[str, str]:
    return auth.tenant_id, auth.user_id


def _slug(value: str) -> str:
    slug = "".join(char.lower() if char.isalnum() else "-" for char in value).strip("-")
    return slug or "category"


def build_profile_from_answers(answers: OnboardingAnswers) -> Profile:
    """Derive a Profile from onboarding answers. Shared by all graph backends."""
    categories = answers.categories or [
        Category(id=_slug(name), label=name, default_privacy="internal")
        for name in answers.what_to_store
    ]
    if not categories:
        categories = [
            Category(id="profile", label="Profile"),
            Category(id="projects", label="Projects"),
            Category(id="trackers", label="Trackers"),
        ]
    return Profile(
        goals=answers.goals,
        categories=categories,
        tone=answers.tone,
        preferences=answers.preferences,
        privacy_rules=answers.privacy_rules,
        update_policy=answers.update_policy,
    )


def prepare_upsert(current: MemoryItem | None, incoming: MemoryItem) -> MemoryItem | None:
    """Return the item to persist, or None when it is identical to the current version.

    When an incoming item reuses or regresses the stored version number, bump it so
    history stays monotonic. Shared by all graph backends.
    """
    if current and current.content == incoming.content and current.metadata == incoming.metadata:
        return None
    if current and incoming.metadata.version <= current.metadata.version:
        incoming = incoming.model_copy(
            update={
                "metadata": incoming.metadata.model_copy(
                    update={"version": current.metadata.version + 1}
                )
            }
        )
    return incoming


def build_updated_item(
    current: MemoryItem, content: str, metadata_patch: dict[str, object] | None
) -> tuple[MemoryItem, MemoryItem]:
    """Return (superseded snapshot, new current item) for an update. Backend-agnostic."""
    superseded = current.model_copy(
        update={
            "metadata": current.metadata.model_copy(
                update={"version_status": VersionStatus.SUPERSEDED}
            )
        }
    )
    patch = dict(metadata_patch or {})
    patch.setdefault("updated", datetime.now(UTC).date())
    metadata = current.metadata.model_copy(
        update={
            **patch,
            "id": current.id,
            "version": current.metadata.version + 1,
            "version_status": VersionStatus.CURRENT,
        }
    )
    new_item = MemoryItem(id=current.id, content=content, metadata=metadata)
    return superseded, new_item


def flatten_proposal(proposal: MemoryProposal) -> dict[str, ProposalItem]:
    """Index every proposal item by id across all confidence buckets."""
    return {
        item.id: item
        for group in [
            proposal.confirmed,
            proposal.inferred,
            proposal.speculative,
            proposal.unresolved,
        ]
        for item in group
    }


def items_from_apply_request(
    proposal: MemoryProposal, request: ApplyMemoryUpdateRequest
) -> list[MemoryItem]:
    """Build the memory items an apply request should upsert (rejections skipped)."""
    proposal_items = flatten_proposal(proposal)
    created: list[MemoryItem] = []
    for decision in request.decisions:
        item = proposal_items[decision.proposal_item_id]
        if decision.decision == ProposalDecision.REJECT:
            continue
        metadata = item.proposed_metadata.model_copy(
            update={
                "confidence": item.confidence,
                "source_refs": item.evidence_refs,
                "id": decision.target_id or item.target_id or f"mem_{uuid4().hex}",
            }
        )
        if decision.decision == ProposalDecision.KEEP_BOTH:
            metadata = metadata.model_copy(update={"confidence": Confidence.UNRESOLVED})
        created.append(MemoryItem.create(item.summary, metadata))
    return created


def _matches_filters(item: MemoryItem, filters: RetrievalFilters) -> bool:
    metadata = item.metadata
    if filters.type and metadata.type != filters.type:
        return False
    if filters.category and metadata.category != filters.category:
        return False
    if filters.confidence and metadata.confidence != filters.confidence:
        return False
    if filters.privacy and metadata.privacy != filters.privacy:
        return False
    if filters.memory_role and metadata.memory_role != filters.memory_role:
        return False
    if not filters.include_private and metadata.privacy not in {Privacy.PUBLIC, Privacy.INTERNAL}:
        return False
    if not filters.include_archived and metadata.memory_role == MemoryRole.ARCHIVE:
        return False
    return not (filters.tags and not set(filters.tags).issubset(set(metadata.tags)))


def _query_matches_item(query: str, item: MemoryItem) -> bool:
    lowered = query.lower()
    haystack = _search_haystack(item)
    if lowered in haystack:
        return True
    tokens = _query_tokens(lowered)
    haystack_tokens = _query_tokens(haystack)
    return bool(tokens.intersection(haystack_tokens))


def _query_score(query: str | None, item: MemoryItem) -> int:
    if not query:
        return 0
    lowered = query.lower()
    haystack = _search_haystack(item)
    score = 10 if lowered in haystack else 0
    tokens = _query_tokens(lowered)
    haystack_tokens = _query_tokens(haystack)
    score += 2 * len(tokens.intersection(haystack_tokens))
    tag_tokens = _query_tokens(" ".join(item.metadata.tags))
    score += 3 * len(tokens.intersection(tag_tokens))
    return score


def _trim_by_query_score(query: str | None, items: list[MemoryItem]) -> list[MemoryItem]:
    if not query or not items:
        return items
    top_score = _query_score(query, items[0])
    if top_score < 6:
        return items
    cutoff = max(4, top_score // 2)
    return [item for item in items if _query_score(query, item) >= cutoff]


def _search_haystack(item: MemoryItem) -> str:
    metadata = item.metadata
    parts = [
        item.id,
        item.content,
        metadata.type,
        metadata.category or "",
        *metadata.tags,
        *metadata.entity_ids,
    ]
    return " ".join(parts).lower()


def _query_tokens(value: str) -> set[str]:
    tokens: set[str] = set()
    for raw_token in value.split():
        token = _clean_token(raw_token)
        if len(token) <= 2:
            continue
        tokens.update(_expand_token(token))
    return tokens


def _clean_token(token: str) -> str:
    return token.strip("?:,.!'-_").lower()


def _expand_token(token: str) -> set[str]:
    aliases = {
        "fav": {"fav", "favorite", "favourite"},
        "favorite": {"fav", "favorite", "favourite"},
        "favourite": {"fav", "favorite", "favourite"},
        "food": {"food", "foods", "veggie", "vegetable", "vegetables"},
        "foods": {"food", "foods", "veggie", "vegetable", "vegetables"},
        "veggie": {"food", "foods", "veggie", "vegetable", "vegetables"},
        "vegetable": {"food", "foods", "veggie", "vegetable", "vegetables"},
        "vegetables": {"food", "foods", "veggie", "vegetable", "vegetables"},
        "prefer": {"prefer", "prefers", "preferred", "preference", "likes", "like"},
        "prefers": {"prefer", "prefers", "preferred", "preference", "likes", "like"},
        "preferred": {"prefer", "prefers", "preferred", "preference", "likes", "like"},
        "preference": {"prefer", "prefers", "preferred", "preference", "likes", "like"},
        "likes": {"prefer", "prefers", "preferred", "preference", "likes", "like"},
        "like": {"prefer", "prefers", "preferred", "preference", "likes", "like"},
        "love": {"love", "loves", "like", "likes", "enjoy", "enjoys", "preference"},
        "loves": {"love", "loves", "like", "likes", "enjoy", "enjoys", "preference"},
        "enjoy": {"love", "loves", "like", "likes", "enjoy", "enjoys", "preference"},
        "enjoys": {"love", "loves", "like", "likes", "enjoy", "enjoys", "preference"},
        "hobby": {"hobby", "hobbies", "activity", "activities", "preference"},
        "hobbies": {"hobby", "hobbies", "activity", "activities", "preference"},
        "activity": {"hobby", "hobbies", "activity", "activities", "preference"},
        "activities": {"hobby", "hobbies", "activity", "activities", "preference"},
        "walk": {"walk", "walking", "walks"},
        "walking": {"walk", "walking", "walks"},
        "walks": {"walk", "walking", "walks"},
        "plant": {"plant", "plants", "succulent", "succulents", "botanical"},
        "plants": {"plant", "plants", "succulent", "succulents", "botanical"},
        "succulent": {"plant", "plants", "succulent", "succulents", "botanical"},
        "succulents": {"plant", "plants", "succulent", "succulents", "botanical"},
    }
    return aliases.get(token, {token})
