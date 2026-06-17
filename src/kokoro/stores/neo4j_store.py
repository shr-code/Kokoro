from __future__ import annotations

import json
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
from kokoro.stores.graph import (
    InMemoryGraphStore,
    _matches_filters,
    _query_matches_item,
    _query_score,
    _trim_by_query_score,
)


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
        data = rows[0]["data"]
        if isinstance(data, str):
            data = json.loads(data)
        return Profile.model_validate(data)

    async def save_profile(self, auth: AuthContext, answers: OnboardingAnswers) -> Profile:
        profile = await super().save_profile(auth, answers)
        query = """
        MERGE (p:Profile {tenant_id: $tenant_id, user_id: $user_id})
        SET p.data = $data, p.updated_at = datetime()
        """
        await self._run(
            query, {**_auth_params(auth), "data": json.dumps(profile.model_dump(mode="json"))}
        )
        return profile

    async def upsert_item(self, auth: AuthContext, item: MemoryItem) -> MemoryItem:
        stored = await super().upsert_item(auth, item)
        fact_query = """
        MERGE (f:Fact {tenant_id: $tenant_id, user_id: $user_id, id: $id})
        SET f.content = $content,
            f.metadata = $metadata,
            f.version = $version,
            f.version_status = $version_status,
            f.updated_at = datetime()
        """
        params = {
            **_auth_params(auth),
            "id": stored.id,
            "content": stored.content,
            "metadata": json.dumps(stored.metadata.model_dump(mode="json")),
            "version": stored.metadata.version,
            "version_status": stored.metadata.version_status,
        }
        await self._run(fact_query, params)
        if stored.metadata.entity_ids:
            link_query = """
            MATCH (f:Fact {tenant_id: $tenant_id, user_id: $user_id, id: $id})
            UNWIND $entity_ids AS entity_id
            MERGE (e:Entity {tenant_id: $tenant_id, user_id: $user_id, id: entity_id})
            MERGE (e)-[:HAS_FACT]->(f)
            """
            await self._run(
                link_query,
                {**_auth_params(auth), "id": stored.id, "entity_ids": stored.metadata.entity_ids},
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
        if isinstance(metadata, str):
            metadata = json.loads(metadata)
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
            params = triple.model_dump(mode="json")
            params["properties"] = json.dumps(params.get("properties") or {})
            await self._run(query, {**_auth_params(auth), **params})

    async def store_proposal(self, auth: AuthContext, proposal: MemoryProposal) -> MemoryProposal:
        stored = await super().store_proposal(auth, proposal)
        query = """
        MERGE (p:Proposal {tenant_id: $tenant_id, user_id: $user_id, id: $id})
        SET p.data = $data, p.updated_at = datetime()
        """
        await self._run(
            query,
            {
                **_auth_params(auth),
                "id": stored.id,
                "data": json.dumps(stored.model_dump(mode="json")),
            },
        )
        return stored

    async def apply_proposal(
        self, auth: AuthContext, request: ApplyMemoryUpdateRequest
    ) -> list[MemoryItem]:
        return await super().apply_proposal(auth, request)

    async def search_items(
        self, auth: AuthContext, query: str | None, filters: RetrievalFilters
    ) -> list[MemoryItem]:
        items, _total = await self.list_items(auth, query, filters)
        return items

    async def list_items(
        self, auth: AuthContext, query: str | None, filters: RetrievalFilters
    ) -> tuple[list[MemoryItem], int]:
        cypher = """
        MATCH (f:Fact {tenant_id: $tenant_id, user_id: $user_id})
        RETURN f.id AS id, f.content AS content, f.metadata AS metadata
        """
        rows = await self._run(cypher, _auth_params(auth))
        results: list[MemoryItem] = []
        for row in rows:
            item = _memory_item_from_row(row)
            if not _matches_filters(item, filters):
                continue
            if query and not _query_matches_item(query, item):
                continue
            results.append(item)
        results.sort(
            key=lambda item: (
                _query_score(query, item),
                item.metadata.updated,
                item.metadata.reinforcement_score,
            ),
            reverse=True,
        )
        results = _trim_by_query_score(query, results)
        total = len(results)
        start = filters.offset
        end = start + filters.limit
        return results[start:end], total

    async def get_entity(self, auth: AuthContext, entity_id: str) -> Entity | None:
        query = """
        MATCH (e:Entity {tenant_id: $tenant_id, user_id: $user_id, id: $entity_id})
        OPTIONAL MATCH (e)-[:HAS_FACT]->(f:Fact {tenant_id: $tenant_id, user_id: $user_id})
        RETURN e.id AS id, collect({
            id: f.id,
            content: f.content,
            metadata: f.metadata
        }) AS facts
        """
        rows = await self._run(query, {**_auth_params(auth), "entity_id": entity_id})
        if not rows:
            return None
        facts = [
            _memory_item_from_row(row)
            for row in rows[0].get("facts", [])
            if row.get("id") is not None
        ]
        relationships = await self.get_related(auth, entity_id, depth=1)
        source_refs = sorted(
            {source_ref for fact in facts for source_ref in fact.metadata.source_refs}
        )
        return Entity(
            id=entity_id,
            name=entity_id,
            facts=facts,
            relationships=relationships,
            source_refs=source_refs,
            confidence=facts[0].metadata.confidence if facts else "inferred",
            privacy=facts[0].metadata.privacy if facts else "internal",
        )

    async def get_related(
        self, auth: AuthContext, entity_id: str, depth: int
    ) -> list[RelationshipTriple]:
        depth = max(1, min(depth, 4))
        query = f"""
        MATCH path=(e:Entity {{tenant_id: $tenant_id, user_id: $user_id, id: $entity_id}})
            -[rels*1..{depth}]-
            (n:Entity {{tenant_id: $tenant_id, user_id: $user_id}})
        WHERE all(node IN nodes(path) WHERE node:Entity
            AND node.tenant_id = $tenant_id
            AND node.user_id = $user_id)
        UNWIND rels AS r
        WITH DISTINCT startNode(r) AS source, type(r) AS relationship,
            endNode(r) AS target, r.properties AS properties
        RETURN source.id AS source_id,
            relationship,
            target.id AS target_id,
            properties
        """
        rows = await self._run(query, {**_auth_params(auth), "entity_id": entity_id})
        return [
            RelationshipTriple(
                source_id=row["source_id"],
                relationship=row["relationship"],
                target_id=row["target_id"],
                properties=_json_object(row.get("properties")),
            )
            for row in rows
        ]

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


def _memory_item_from_row(row: dict[str, Any]) -> MemoryItem:
    metadata = row["metadata"]
    if isinstance(metadata, str):
        metadata = json.loads(metadata)
    return MemoryItem(id=row["id"], content=row["content"], metadata=metadata)


def _json_object(value: Any) -> dict[str, Any]:
    if isinstance(value, str):
        parsed = json.loads(value)
        return parsed if isinstance(parsed, dict) else {}
    return value if isinstance(value, dict) else {}
