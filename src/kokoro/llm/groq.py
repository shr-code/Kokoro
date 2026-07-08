from __future__ import annotations

from abc import ABC, abstractmethod

from kokoro.config import Settings
from kokoro.models import MemoryItem, RelationshipTriple


class LLMProvider(ABC):
    @abstractmethod
    async def synthesize(
        self, query: str, items: list[MemoryItem], triples: list[RelationshipTriple]
    ) -> str:
        """Create a natural language answer from retrieved context."""


class ExtractiveLLMProvider(LLMProvider):
    async def synthesize(
        self, query: str, items: list[MemoryItem], triples: list[RelationshipTriple]
    ) -> str:
        del query
        if not items and not triples:
            return "No matching Kokoro context was found."
        snippets = [item.content.strip() for item in items[:5]]
        graph = [
            f"{triple.source_id} -[{triple.relationship}]-> {triple.target_id}"
            for triple in triples[:5]
        ]
        parts = snippets + graph
        return "\n".join(part for part in parts if part)


class GroqLLMProvider(LLMProvider):
    def __init__(self, settings: Settings) -> None:
        if not settings.groq_api_key:
            raise ValueError("GROQ_API_KEY is required for Groq synthesis")
        from groq import AsyncGroq

        self._client = AsyncGroq(
            api_key=settings.groq_api_key,
            timeout=settings.kokoro_external_timeout_seconds,
        )
        self._model = settings.groq_model

    async def synthesize(
        self, query: str, items: list[MemoryItem], triples: list[RelationshipTriple]
    ) -> str:
        context_lines = [f"- {item.id}: {item.content}" for item in items[:10]]
        context_lines.extend(
            f"- {triple.source_id} -[{triple.relationship}]-> {triple.target_id}"
            for triple in triples[:10]
        )
        response = await self._client.chat.completions.create(
            model=self._model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Answer using only the supplied Kokoro memory context. "
                        "If context is insufficient, say so briefly."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Question: {query}\n\nContext:\n" + "\n".join(context_lines),
                },
            ],
            temperature=0,
        )
        return response.choices[0].message.content or ""
