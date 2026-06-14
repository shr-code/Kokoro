from __future__ import annotations

from abc import ABC, abstractmethod

from kokoro.models import AuthContext, RetrievalFilters, VectorRecord


class VectorBackend(ABC):
    @abstractmethod
    async def upsert(
        self, auth: AuthContext, record: VectorRecord, namespace: str | None = None
    ) -> None: ...

    @abstractmethod
    async def query(
        self,
        auth: AuthContext,
        vector: list[float],
        filters: RetrievalFilters,
        namespace: str | None = None,
    ) -> list[VectorRecord]: ...

    @abstractmethod
    async def delete(
        self,
        auth: AuthContext,
        item_id: str,
        namespace: str | None = None,
    ) -> None: ...
