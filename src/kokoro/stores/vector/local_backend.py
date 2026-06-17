from __future__ import annotations

import math

from kokoro.models import AuthContext, RetrievalFilters, VectorRecord
from kokoro.stores.vector.base import VectorBackend


class LocalVectorBackend(VectorBackend):
    """Local vector backend used for tests and privacy-preserving stdio mode."""

    def __init__(self) -> None:
        self.records: dict[str, dict[str, VectorRecord]] = {}
        self.upserted_ids: list[str] = []

    async def upsert(
        self, auth: AuthContext, record: VectorRecord, namespace: str | None = None
    ) -> None:
        ns = namespace or auth.namespace
        self.records.setdefault(ns, {})[record.id] = record
        self.upserted_ids.append(record.id)

    async def query(
        self,
        auth: AuthContext,
        vector: list[float],
        filters: RetrievalFilters,
        namespace: str | None = None,
    ) -> list[VectorRecord]:
        ns = namespace or auth.namespace
        scored: list[VectorRecord] = []
        for record in self.records.get(ns, {}).values():
            if not _metadata_matches(record, filters):
                continue
            score = _cosine(vector, record.values)
            scored.append(record.model_copy(update={"score": score}))
        scored.sort(key=lambda record: record.score or 0.0, reverse=True)
        return scored[: filters.limit]

    async def delete(self, auth: AuthContext, item_id: str, namespace: str | None = None) -> None:
        ns = namespace or auth.namespace
        self.records.get(ns, {}).pop(item_id, None)


def _metadata_matches(record: VectorRecord, filters: RetrievalFilters) -> bool:
    metadata = record.metadata
    for field in ["type", "category", "confidence", "privacy", "memory_role"]:
        value = getattr(filters, field)
        if value and metadata.get(field) != value:
            return False
    if not filters.include_private and metadata.get("privacy") not in {"public", "internal"}:
        return False
    if not filters.include_archived and metadata.get("memory_role") == "archive":
        return False
    if filters.tags and not set(filters.tags).issubset(set(metadata.get("tags", []))):
        return False
    return metadata.get("version_status") == "current"


def _cosine(left: list[float], right: list[float]) -> float:
    numerator = sum(a * b for a, b in zip(left, right, strict=False))
    left_norm = math.sqrt(sum(a * a for a in left))
    right_norm = math.sqrt(sum(b * b for b in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return numerator / (left_norm * right_norm)
