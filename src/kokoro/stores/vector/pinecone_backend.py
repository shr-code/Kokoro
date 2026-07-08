from __future__ import annotations

import asyncio

from kokoro.config import Settings
from kokoro.models import AuthContext, RetrievalFilters, VectorRecord
from kokoro.stores.vector.base import VectorBackend


class PineconeBackend(VectorBackend):
    def __init__(self, settings: Settings) -> None:
        if not settings.pinecone_api_key:
            raise ValueError("PINECONE_API_KEY is required for Pinecone")
        from pinecone import ServerlessSpec
        from pinecone.grpc import PineconeGRPC as Pinecone

        self._pc = Pinecone(api_key=settings.pinecone_api_key)
        self._index_name = settings.pinecone_index
        if not self._pc.has_index(self._index_name):
            self._pc.create_index(
                name=self._index_name,
                vector_type="dense",
                dimension=settings.openai_embedding_dimensions,
                metric="cosine",
                spec=ServerlessSpec(
                    cloud=settings.pinecone_cloud,
                    region=settings.pinecone_region,
                ),
                deletion_protection="disabled",
            )
        self._index = self._pc.Index(self._index_name)

    async def upsert(
        self, auth: AuthContext, record: VectorRecord, namespace: str | None = None
    ) -> None:
        ns = namespace or auth.namespace
        # The gRPC client is synchronous; offload to a thread so it doesn't block the loop.
        await asyncio.to_thread(
            self._index.upsert,
            vectors=[
                {
                    "id": record.id,
                    "values": record.values,
                    "metadata": {k: v for k, v in record.metadata.items() if v is not None},
                }
            ],
            namespace=ns,
        )

    async def query(
        self,
        auth: AuthContext,
        vector: list[float],
        filters: RetrievalFilters,
        namespace: str | None = None,
    ) -> list[VectorRecord]:
        ns = namespace or auth.namespace
        response = await asyncio.to_thread(
            self._index.query,
            namespace=ns,
            vector=vector,
            top_k=filters.limit,
            include_metadata=True,
            filter=_pinecone_filter(auth, filters),
        )
        records: list[VectorRecord] = []
        for match in response.matches:
            metadata = dict(match.metadata or {})
            content = str(metadata.pop("content", ""))
            records.append(
                VectorRecord(
                    id=match.id,
                    values=[],
                    metadata=metadata,
                    content=content,
                    score=match.score,
                )
            )
        return records

    async def delete(self, auth: AuthContext, item_id: str, namespace: str | None = None) -> None:
        ns = namespace or auth.namespace
        await asyncio.to_thread(self._index.delete, ids=[item_id], namespace=ns)


def _pinecone_filter(auth: AuthContext, filters: RetrievalFilters) -> dict[str, object]:
    query_filter: dict[str, object] = {
        "user_id": {"$eq": auth.user_id},
        "version_status": {"$eq": "current"},
    }
    if not filters.include_archived:
        query_filter["memory_role"] = {"$ne": "archive"}
    if filters.type:
        query_filter["type"] = {"$eq": filters.type}
    if filters.category:
        query_filter["category"] = {"$eq": filters.category}
    if filters.confidence:
        query_filter["confidence"] = {"$eq": filters.confidence}
    if filters.privacy:
        query_filter["privacy"] = {"$eq": filters.privacy}
    elif not filters.include_private:
        query_filter["privacy"] = {"$in": ["public", "internal"]}
    if filters.memory_role:
        query_filter["memory_role"] = {"$eq": filters.memory_role}
    return query_filter
