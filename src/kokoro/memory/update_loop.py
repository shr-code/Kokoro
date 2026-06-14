from __future__ import annotations

from uuid import uuid4

from kokoro.models import (
    ApplyMemoryUpdateRequest,
    AuthContext,
    Confidence,
    KokoroMetadata,
    MemoryItem,
    MemoryProposal,
    ProposalItem,
)
from kokoro.stores import GraphStore


class MemoryUpdateLoop:
    def __init__(self, graph: GraphStore) -> None:
        self._graph = graph

    async def propose(
        self, auth: AuthContext, summary: str, evidence_refs: list[str]
    ) -> MemoryProposal:
        confidence = self._classify(summary, evidence_refs)
        item = ProposalItem(
            id=f"proposal_item_{uuid4().hex}",
            summary=summary,
            confidence=confidence,
            evidence_refs=evidence_refs,
            proposed_metadata=KokoroMetadata(
                confidence=confidence,
                source_refs=evidence_refs,
                evidence_count=len(set(evidence_refs)),
                reinforcement_score=min(1.0, 0.2 + 0.2 * len(set(evidence_refs))),
            ),
        )
        proposal = MemoryProposal(
            id=f"proposal_{uuid4().hex}",
            summary=summary,
            evidence_refs=evidence_refs,
        )
        getattr(proposal, confidence.value).append(item)
        return await self._graph.store_proposal(auth, proposal)

    async def apply(self, auth: AuthContext, request: ApplyMemoryUpdateRequest) -> list[MemoryItem]:
        return await self._graph.apply_proposal(auth, request)

    def _classify(self, summary: str, evidence_refs: list[str]) -> Confidence:
        lowered = summary.lower()
        if any(word in lowered for word in ["maybe", "might", "possibly"]):
            return Confidence.SPECULATIVE
        if any(word in lowered for word in ["conflict", "contradict", "unclear"]):
            return Confidence.UNRESOLVED
        if len(set(evidence_refs)) >= 2:
            return Confidence.CONFIRMED
        return Confidence.INFERRED
