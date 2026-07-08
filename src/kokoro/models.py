from __future__ import annotations

from datetime import UTC, date, datetime
from enum import StrEnum
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator


class Privacy(StrEnum):
    PUBLIC = "public"
    INTERNAL = "internal"
    PRIVATE = "private"
    SENSITIVE = "sensitive"


class MemoryRole(StrEnum):
    ALWAYS_ON = "always_on"
    RETRIEVABLE = "retrievable"
    GATED = "gated"
    ARCHIVE = "archive"


class Confidence(StrEnum):
    CONFIRMED = "confirmed"
    INFERRED = "inferred"
    SPECULATIVE = "speculative"
    UNRESOLVED = "unresolved"


class ItemStatus(StrEnum):
    ACTIVE = "active"
    STABLE = "stable"
    ARCHIVED = "archived"


class VersionStatus(StrEnum):
    CURRENT = "current"
    SUPERSEDED = "superseded"


class UpdatePolicy(StrEnum):
    AUTO_UPDATE = "auto-update"
    ASK_ME = "ask-me"
    KEEP_BOTH = "keep-both"


class QueryMode(StrEnum):
    AUTO = "auto"
    SEMANTIC = "semantic"
    GRAPH = "graph"
    GRAPHRAG = "graphrag"


class AgentName(StrEnum):
    CODEX = "codex"
    CURSOR = "cursor"
    CLAUDE_CODE = "claude-code"
    ANTIGRAVITY = "antigravity"
    KIRO = "kiro"
    GENERIC = "generic"


class ProposalDecision(StrEnum):
    ACCEPT = "accept"
    REJECT = "reject"
    KEEP_BOTH = "keep-both"


class RouteDestination(StrEnum):
    HOSTED = "hosted"
    LOCAL = "local"
    GRAPH_ONLY = "graph_only"
    EXCLUDED = "excluded"


class AuthContext(BaseModel):
    user_id: str
    tenant_id: str
    roles: list[str] = Field(default_factory=list)
    scopes: list[str] = Field(default_factory=list)
    clearance: Privacy = Privacy.INTERNAL
    token_id: str | None = None
    expires_at: int | None = None

    @property
    def namespace(self) -> str:
        return f"{self.tenant_id}:{self.user_id}"


class KokoroMetadata(BaseModel):
    model_config = ConfigDict(extra="allow", use_enum_values=True)

    id: str | None = None
    type: str = "fact"
    status: ItemStatus = ItemStatus.ACTIVE
    confidence: Confidence = Confidence.INFERRED
    privacy: Privacy = Privacy.INTERNAL
    memory_role: MemoryRole = MemoryRole.RETRIEVABLE
    source_refs: list[str] = Field(default_factory=list)
    entity_ids: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    reinforcement_score: float = Field(default=0.0, ge=0.0, le=1.0)
    evidence_count: int = Field(default=0, ge=0)
    created: date = Field(default_factory=lambda: datetime.now(UTC).date())
    updated: date = Field(default_factory=lambda: datetime.now(UTC).date())
    version: int = Field(default=1, ge=1)
    version_status: VersionStatus = VersionStatus.CURRENT
    category: str | None = None
    key: str | None = None
    next_action: str | None = None
    next_action_date: date | None = None

    @field_validator("tags", "source_refs", "entity_ids", mode="before")
    @classmethod
    def _coerce_string_list(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            return [value]
        return list(value)


class MemoryItem(BaseModel):
    id: str
    content: str
    metadata: KokoroMetadata
    score: float | None = None

    @classmethod
    def create(cls, content: str, metadata: KokoroMetadata) -> MemoryItem:
        item_id = metadata.id or f"mem_{uuid4().hex}"
        normalized = metadata.model_copy(update={"id": item_id})
        return cls(id=item_id, content=content, metadata=normalized)


class RelationshipTriple(BaseModel):
    source_id: str
    relationship: str
    target_id: str
    properties: dict[str, Any] = Field(default_factory=dict)


class Entity(BaseModel):
    id: str
    type: str = "entity"
    name: str
    aliases: list[str] = Field(default_factory=list)
    facts: list[MemoryItem] = Field(default_factory=list)
    relationships: list[RelationshipTriple] = Field(default_factory=list)
    source_refs: list[str] = Field(default_factory=list)
    confidence: Confidence = Confidence.INFERRED
    privacy: Privacy = Privacy.INTERNAL


class Category(BaseModel):
    id: str
    label: str
    description: str | None = None
    default_privacy: Privacy = Privacy.INTERNAL
    metadata_schema: dict[str, Any] = Field(default_factory=dict)


class ProfileVocabulary(BaseModel):
    """Per-user vocabulary that drives metadata normalization and query routing.

    All fields are additive over the generic defaults in ``kokoro.vocabulary`` — the engine
    unions these with the built-in relationship/tracker/preference terms, so a profile only
    needs to carry the *personal* parts (names, personal topics, personal synonyms). This is
    where onboarding puts data that used to be hardcoded in the engine.
    """

    entity_aliases: dict[str, list[str]] = Field(default_factory=dict)
    tag_rules: dict[str, list[str]] = Field(default_factory=dict)
    synonym_groups: list[list[str]] = Field(default_factory=list)
    graph_query_markers: list[str] = Field(default_factory=list)
    private_query_markers: list[str] = Field(default_factory=list)


class Profile(BaseModel):
    id: str = "profile"
    goals: list[str] = Field(default_factory=list)
    categories: list[Category] = Field(default_factory=list)
    tone: dict[str, Any] = Field(default_factory=dict)
    preferences: dict[str, Any] = Field(default_factory=dict)
    privacy_rules: dict[str, Any] = Field(default_factory=dict)
    update_policy: UpdatePolicy = UpdatePolicy.ASK_ME
    vocabulary: ProfileVocabulary = Field(default_factory=ProfileVocabulary)


class OnboardingQuestion(BaseModel):
    id: str
    title: str
    prompt: str
    stores_as: str
    response_type: Literal["list", "object", "choice"] = "list"
    choices: list[str] = Field(default_factory=list)


class OnboardingAnswers(BaseModel):
    goals: list[str] = Field(default_factory=list)
    what_to_store: list[str] = Field(default_factory=list)
    categories: list[Category] = Field(default_factory=list)
    metadata_fields: dict[str, list[str]] = Field(default_factory=dict)
    privacy_rules: dict[str, Any] = Field(default_factory=dict)
    update_policy: UpdatePolicy = UpdatePolicy.ASK_ME
    tone: dict[str, Any] = Field(default_factory=dict)
    preferences: dict[str, Any] = Field(default_factory=dict)
    vocabulary: ProfileVocabulary = Field(default_factory=ProfileVocabulary)


class RetrievalFilters(BaseModel):
    type: str | None = None
    category: str | None = None
    confidence: Confidence | None = None
    privacy: Privacy | None = None
    memory_role: MemoryRole | None = None
    tags: list[str] = Field(default_factory=list)
    limit: int = Field(default=8, ge=1, le=50)
    offset: int = Field(default=0, ge=0)
    include_private: bool = False
    include_archived: bool = False


class StoreContextRequest(BaseModel):
    content: str = Field(min_length=1)
    metadata: KokoroMetadata = Field(default_factory=KokoroMetadata)


class QueryContextRequest(BaseModel):
    query: str = Field(min_length=1)
    filters: RetrievalFilters = Field(default_factory=RetrievalFilters)
    mode: QueryMode = QueryMode.AUTO


class UpdateContextRequest(BaseModel):
    id: str
    content: str = Field(min_length=1)
    metadata: dict[str, Any] | None = None


class CorrectionRequest(BaseModel):
    id: str
    correction: str = Field(min_length=1)
    evidence: list[str] = Field(default_factory=list)


class ProposalItem(BaseModel):
    id: str
    summary: str
    confidence: Confidence
    evidence_refs: list[str] = Field(default_factory=list)
    target_id: str | None = None
    proposed_metadata: KokoroMetadata = Field(default_factory=KokoroMetadata)


class MemoryProposal(BaseModel):
    id: str
    summary: str
    evidence_refs: list[str] = Field(default_factory=list)
    confirmed: list[ProposalItem] = Field(default_factory=list)
    inferred: list[ProposalItem] = Field(default_factory=list)
    speculative: list[ProposalItem] = Field(default_factory=list)
    unresolved: list[ProposalItem] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class ProposalDecisionInput(BaseModel):
    proposal_item_id: str
    decision: ProposalDecision
    target_id: str | None = None


class ApplyMemoryUpdateRequest(BaseModel):
    proposal_id: str
    decisions: list[ProposalDecisionInput]


class IngestConversationRequest(BaseModel):
    source: str = Field(min_length=1)
    source_system: str = Field(min_length=1)


class ToolResult(BaseModel):
    ok: bool = True
    message: str
    data: dict[str, Any] = Field(default_factory=dict)


class QueryResult(BaseModel):
    mode: QueryMode
    answer: str
    items: list[MemoryItem] = Field(default_factory=list)
    triples: list[RelationshipTriple] = Field(default_factory=list)
    synthesized_with_hosted_llm: bool = False
    private_scope_used: bool = False


class VectorRecord(BaseModel):
    id: str
    values: list[float]
    metadata: dict[str, Any]
    content: str
    score: float | None = None
