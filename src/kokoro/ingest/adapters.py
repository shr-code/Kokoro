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
    """Reads a file's contents as an ingestion source.

    Reads are confined to ``ingest_root`` (from ``KOKORO_INGEST_ROOT``). This adapter is not
    wired into any tool unless that root is configured, preventing arbitrary filesystem reads.
    """

    def __init__(self, ingest_root: str) -> None:
        self._root = Path(ingest_root).resolve()

    async def parse(self, source: str, source_system: str) -> list[StoreContextRequest]:
        path = Path(source).resolve()
        if path != self._root and self._root not in path.parents:
            raise ValueError(f"Refusing to read {source!r}: outside KOKORO_INGEST_ROOT")
        content = path.read_text(encoding="utf-8")
        return await ManualIngestionAdapter().parse(content, source_system)
