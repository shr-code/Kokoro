from __future__ import annotations

from dataclasses import dataclass

from kokoro.config import PrivateVectorStrategy, Settings
from kokoro.models import AuthContext, KokoroMetadata, MemoryRole, Privacy, RouteDestination


@dataclass(frozen=True)
class PrivacyDecision:
    destination: RouteDestination
    allow_hosted_embedding: bool
    allow_hosted_vector: bool
    allow_hosted_llm: bool
    reason: str


class PrivacyRouter:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def route_write(self, metadata: KokoroMetadata) -> PrivacyDecision:
        if metadata.memory_role == MemoryRole.ARCHIVE:
            return PrivacyDecision(
                RouteDestination.EXCLUDED,
                False,
                False,
                False,
                "archive items are excluded from default vector indexing",
            )
        if metadata.privacy in {Privacy.PUBLIC, Privacy.INTERNAL} and metadata.memory_role in {
            MemoryRole.ALWAYS_ON,
            MemoryRole.RETRIEVABLE,
        }:
            return PrivacyDecision(
                RouteDestination.HOSTED,
                True,
                True,
                True,
                "public/internal retrievable content may use hosted services",
            )
        if self._settings.kokoro_private_vector_strategy == PrivateVectorStrategy.HOSTED:
            return PrivacyDecision(
                RouteDestination.HOSTED,
                True,
                True,
                False,
                "private/sensitive content uses hosted vectorization but not hosted synthesis",
            )
        if self._settings.kokoro_private_vector_strategy == PrivateVectorStrategy.LOCAL:
            return PrivacyDecision(
                RouteDestination.LOCAL,
                False,
                False,
                False,
                "private/sensitive content uses local-only vectorization",
            )
        return PrivacyDecision(
            RouteDestination.GRAPH_ONLY,
            False,
            False,
            False,
            "private/sensitive/gated content is graph-only by default",
        )

    def can_retrieve(
        self,
        auth: AuthContext,
        metadata: KokoroMetadata,
        filters_include_private: bool,
    ) -> bool:
        if metadata.version_status != "current":
            return False
        if metadata.memory_role == MemoryRole.ARCHIVE:
            return False
        if metadata.privacy in {Privacy.PUBLIC, Privacy.INTERNAL}:
            return True
        return filters_include_private and auth.clearance == Privacy.SENSITIVE

    def can_send_to_hosted_llm(self, metadata: KokoroMetadata) -> bool:
        decision = self.route_write(metadata)
        return decision.allow_hosted_llm
