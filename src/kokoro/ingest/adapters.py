from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from kokoro.models import KokoroMetadata, StoreContextRequest


class IngestionAdapter(ABC):
    @abstractmethod
    async def parse(self, source: str, source_system: str) -> list[StoreContextRequest]:
        """Convert source content into candidate context writes."""


class ManualIngestionAdapter(IngestionAdapter):
    async def parse(self, source: str, source_system: str) -> list[StoreContextRequest]:
        metadata = KokoroMetadata(
            type="source",
            source_refs=[source_system],
            tags=[f"source/{source_system}"],
            confidence="inferred",
        )
        return [StoreContextRequest(content=source, metadata=metadata)]


class FileIngestionAdapter(IngestionAdapter):
    async def parse(self, source: str, source_system: str) -> list[StoreContextRequest]:
        path = Path(source)
        content = path.read_text(encoding="utf-8")
        return await ManualIngestionAdapter().parse(content, source_system)
