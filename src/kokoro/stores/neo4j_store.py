from __future__ import annotations

from typing import Any

from neo4j import AsyncDriver, AsyncGraphDatabase

from kokoro.config import Settings
from kokoro.models import (
    ApplyMemoryUpdateRequest,
    AuthContext,
    Entity,
    MemoryItem,
    MemoryProposal,
    OnboardingAnswers,
    Profile,
    RelationshipTriple,
    RetrievalFilters,
)
from kokoro.stores.graph import InMemoryGraphStore


class Neo4jGraphStore(InMemoryGraphStore):
    """Neo4j-backed graph store with an in-memory-compatible API.

    The methods write/read canonical item/profile data in Neo4j when credentials are
    configured. The inherited in-memory behavior remains useful for tests and for
    local stdio development without live services.
    """

    def __init__(self, settings: Settings) -> None:
        super().__init__()
        if not settings.neo4j_uri or not settings.neo4j_user or not settings.neo4j_password:
            raise ValueError("NEO4J_URI, NEO4J_USER, and NEO4J_PASSWORD are required")
        self._database = settings.neo4j_database
        self._driver: AsyncDriver = AsyncGraphDatabase.driver(
            settings.neo4j_uri,
            auth=(settings.neo4j_user, settings.neo4j_password),
        )

    async def close(self) -> None:
        await self._driver.close()

    async def get_profile(self, auth: AuthContext) -> Profile | None:
        query = """
        MATCH (p:Profile {tenant_id: $tenant_id, user_id: $user_id})
        RETURN p.data AS data
        """
        rows = await self._run(query, _auth_params(auth))
        if not rows:
            return None
        return Profile.model_validate(rows[0]["data"])

    async def save_profile(self, auth: AuthContext, answers: OnboardingAnswers) -> Profile:
        profile = await super().save_profile(auth, answers)
        query = """
        MERGE (p:Profile {tenant_id: $tenant_id, user_id: $user_id})
        SET p.data = $data, p.updated_at = datetime()
        """
        await self._run(query, {**_auth_params(auth), "data": profile.model_dump(mode="json")})
        return profile

    async def upsert_item(self, auth: AuthContext, item: MemoryItem) -> MemoryItem:
        stored = await super().upsert_item(auth, item)
        query = """
        MERGE (f:Fact {tenant_id: $tenant_id, user_id: $user_id, id: $id})
        SET f.content = $content,
            f.metadata = $metadata,
            f.version = $version,
            f.version_status = $version_status,
            f.updated_at = datetime()
        WITH f
        UNWIND $entity_ids AS entity_id
        MERGE (e:Entity {tenant_id: $tenant_id, user_id: $user_id, id: entity_id})
        MERGE (e)-[:HAS_FACT]->(f)
        """
        await self._run(
            query,
            {
                **_auth_params(auth),
                "id": stored.id,
                "content": stored.content,
                "metadata": stored.metadata.model_dump(mode="json"),
                "version": stored.metadata.version,
                "version_status": stored.metadata.version_status,
                "entity_ids": stored.metadata.entity_ids,
            },
        )
        return stored

    async def update_item(
        self,
        auth: AuthContext,
        item_id: str,
        content: str,
        metadata_patch: dict[str, object] | None,
    ) -> MemoryItem:
        updated = await super().update_item(auth, item_id, content, metadata_patch)
        await self.upsert_item(auth, updated)
        return updated

    async def get_item(self, auth: AuthContext, item_id: str) -> MemoryItem | None:
        query = """
        MATCH (f:Fact {tenant_id: $tenant_id, user_id: $user_id, id: $id})
        RETURN f.content AS content, f.metadata AS metadata
        """
        rows = await self._run(query, {**_auth_params(auth), "id": item_id})
        if not rows:
            return None
        metadata = rows[0]["metadata"]
        return MemoryItem(id=item_id, content=rows[0]["content"], metadata=metadata)

    async def delete_item(self, auth: AuthContext, item_id: str) -> bool:
        deleted = await super().delete_item(auth, item_id)
        query = """
        MATCH (f:Fact {tenant_id: $tenant_id, user_id: $user_id, id: $id})
        DETACH DELETE f
        RETURN count(f) AS deleted
        """
        rows = await self._run(query, {**_auth_params(auth), "id": item_id})
        return bool(deleted or (rows and rows[0].get("deleted")))

    async def add_relationships(self, auth: AuthContext, triples: list[RelationshipTriple]) -> None:
        await super().add_relationships(auth, triples)
        for triple in triples:
            relationship = _safe_relationship(triple.relationship)
            query = f"""
            MERGE (a:Entity {{tenant_id: $tenant_id, user_id: $user_id, id: $source_id}})
            MERGE (b:Entity {{tenant_id: $tenant_id, user_id: $user_id, id: $target_id}})
            MERGE (a)-[r:{relationship}]->(b)
            SET r.properties = $properties
            """
            await self._run(query, {**_auth_params(auth), **triple.model_dump(mode="json")})

    async def store_proposal(self, auth: AuthContext, proposal: MemoryProposal) -> MemoryProposal:
        stored = await super().store_proposal(auth, proposal)
        query = """
        MERGE (p:Proposal {tenant_id: $tenant_id, user_id: $user_id, id: $id})
        SET p.data = $data, p.updated_at = datetime()
        """
        await self._run(
            query,
            {**_auth_params(auth), "id": stored.id, "data": stored.model_dump(mode="json")},
        )
        return stored

    async def apply_proposal(
        self, auth: AuthContext, request: ApplyMemoryUpdateRequest
    ) -> list[MemoryItem]:
        return await super().apply_proposal(auth, request)

    async def search_items(
        self, auth: AuthContext, query: str | None, filters: RetrievalFilters
    ) -> list[MemoryItem]:
        # Keep search semantics aligned with the fake until full Cypher ranking is needed.
        if not self._items.get((auth.tenant_id, auth.user_id)):
            return []
        return await super().search_items(auth, query, filters)

    async def get_entity(self, auth: AuthContext, entity_id: str) -> Entity | None:
        return await super().get_entity(auth, entity_id)

    async def get_related(
        self, auth: AuthContext, entity_id: str, depth: int
    ) -> list[RelationshipTriple]:
        return await super().get_related(auth, entity_id, depth)

    async def _run(self, query: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        records, _, _ = await self._driver.execute_query(
            query,
            params,
            database_=self._database,
        )
        return [record.data() for record in records]


def _auth_params(auth: AuthContext) -> dict[str, str]:
    return {"tenant_id": auth.tenant_id, "user_id": auth.user_id}


def _safe_relationship(value: str) -> str:
    cleaned = "".join(char.upper() if char.isalnum() else "_" for char in value)
    return cleaned.strip("_") or "RELATED_TO"
