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
    GraphStore,
    _matches_filters,
    _query_matches_item,
    _query_score,
    _trim_by_query_score,
    build_profile_from_answers,
    build_updated_item,
    items_from_apply_request,
    prepare_upsert,
)

# Upper bound on rows pulled into Python for query-time scoring. Bounds memory/latency
# so a large tenant never triggers an unbounded fetch; see docs/DECISIONS.md.
_SCORING_FETCH_CAP = 500

_CONSTRAINTS = [
    "// constraint_fact\nCREATE CONSTRAINT kokoro_fact_key IF NOT EXISTS "
    "FOR (f:Fact) REQUIRE (f.tenant_id, f.user_id, f.id) IS UNIQUE",
    "// constraint_entity\nCREATE CONSTRAINT kokoro_entity_key IF NOT EXISTS "
    "FOR (e:Entity) REQUIRE (e.tenant_id, e.user_id, e.id) IS UNIQUE",
    "// constraint_profile\nCREATE CONSTRAINT kokoro_profile_key IF NOT EXISTS "
    "FOR (p:Profile) REQUIRE (p.tenant_id, p.user_id) IS UNIQUE",
    "// constraint_proposal\nCREATE CONSTRAINT kokoro_proposal_key IF NOT EXISTS "
    "FOR (p:Proposal) REQUIRE (p.tenant_id, p.user_id, p.id) IS UNIQUE",
]


class Neo4jGraphStore(GraphStore):
    """Neo4j-backed graph store where Neo4j is the sole source of truth.

    Unlike the previous hybrid, this store holds no per-process state: every read and
    write goes to Neo4j, so a fresh instance can serve items and proposals created by an
    earlier process. Superseded item versions are persisted as ``:FactVersion`` nodes
    chained off the current ``:Fact`` via ``PREVIOUS_VERSION``.
    """

    def __init__(self, settings: Settings, *, driver: AsyncDriver | None = None) -> None:
        self._database = settings.neo4j_database
        if driver is not None:
            self._driver = driver
            return
        if not settings.neo4j_uri or not settings.neo4j_user or not settings.neo4j_password:
            raise ValueError("NEO4J_URI, NEO4J_USER, and NEO4J_PASSWORD are required")
        timeout = settings.kokoro_external_timeout_seconds
        self._driver = AsyncGraphDatabase.driver(
            settings.neo4j_uri,
            auth=(settings.neo4j_user, settings.neo4j_password),
            connection_acquisition_timeout=timeout,
            max_transaction_retry_time=timeout,
        )

    async def initialize(self) -> None:
        for statement in _CONSTRAINTS:
            await self._run(statement, {})

    async def close(self) -> None:
        await self._driver.close()

    async def get_profile(self, auth: AuthContext) -> Profile | None:
        query = """// get_profile
        MATCH (p:Profile {tenant_id: $tenant_id, user_id: $user_id})
        RETURN p.data AS data
        """
        rows = await self._run(query, _auth_params(auth))
        if not rows:
            return None
        return Profile.model_validate(_json_value(rows[0]["data"]))

    async def save_profile(self, auth: AuthContext, answers: OnboardingAnswers) -> Profile:
        profile = build_profile_from_answers(answers)
        query = """// save_profile
        MERGE (p:Profile {tenant_id: $tenant_id, user_id: $user_id})
        SET p.data = $data, p.updated_at = datetime()
        """
        await self._run(
            query, {**_auth_params(auth), "data": json.dumps(profile.model_dump(mode="json"))}
        )
        return profile

    async def upsert_item(self, auth: AuthContext, item: MemoryItem) -> MemoryItem:
        current = await self.get_item(auth, item.id)
        prepared = prepare_upsert(current, item)
        if prepared is None:
            assert current is not None
            return current
        await self._write_fact(auth, prepared)
        return prepared

    async def update_item(
        self,
        auth: AuthContext,
        item_id: str,
        content: str,
        metadata_patch: dict[str, object] | None,
    ) -> MemoryItem:
        current = await self.get_item(auth, item_id)
        if current is None:
            raise KeyError(item_id)
        superseded, new_item = build_updated_item(current, content, metadata_patch)
        await self._write_fact_version(auth, superseded)
        await self._write_fact(auth, new_item)
        return new_item

    async def get_item(self, auth: AuthContext, item_id: str) -> MemoryItem | None:
        query = """// get_fact
        MATCH (f:Fact {tenant_id: $tenant_id, user_id: $user_id, id: $id})
        RETURN f.id AS id, f.content AS content, f.metadata AS metadata
        """
        rows = await self._run(query, {**_auth_params(auth), "id": item_id})
        if not rows:
            return None
        return _memory_item_from_row(rows[0])

    async def delete_item(self, auth: AuthContext, item_id: str) -> bool:
        query = """// delete_fact
        MATCH (f:Fact {tenant_id: $tenant_id, user_id: $user_id, id: $id})
        OPTIONAL MATCH (f)-[:PREVIOUS_VERSION]->(v:FactVersion)
        DETACH DELETE v, f
        RETURN count(f) AS deleted
        """
        rows = await self._run(query, {**_auth_params(auth), "id": item_id})
        return bool(rows and rows[0].get("deleted"))

    async def search_items(
        self,
        auth: AuthContext,
        query: str | None,
        filters: RetrievalFilters,
        synonyms: dict[str, set[str]] | None = None,
    ) -> list[MemoryItem]:
        items, _total = await self.list_items(auth, query, filters, synonyms)
        return items

    async def list_items(
        self,
        auth: AuthContext,
        query: str | None,
        filters: RetrievalFilters,
        synonyms: dict[str, set[str]] | None = None,
    ) -> tuple[list[MemoryItem], int]:
        where, where_params = build_list_where(filters)
        if not query:
            return await self._list_paged(auth, where, where_params, filters)
        return await self._list_scored(auth, query, where, where_params, filters, synonyms)

    async def _list_paged(
        self,
        auth: AuthContext,
        where: str,
        where_params: dict[str, Any],
        filters: RetrievalFilters,
    ) -> tuple[list[MemoryItem], int]:
        base = {**_auth_params(auth), **where_params}
        count_query = f"""// count_facts
        MATCH (f:Fact {{tenant_id: $tenant_id, user_id: $user_id}})
        WHERE {where}
        RETURN count(f) AS total
        """
        count_rows = await self._run(count_query, base)
        total = int(count_rows[0]["total"]) if count_rows else 0
        page_query = f"""// list_facts
        MATCH (f:Fact {{tenant_id: $tenant_id, user_id: $user_id}})
        WHERE {where}
        RETURN f.id AS id, f.content AS content, f.metadata AS metadata
        ORDER BY f.updated DESC, f.reinforcement_score DESC
        SKIP $skip LIMIT $limit
        """
        rows = await self._run(page_query, {**base, "skip": filters.offset, "limit": filters.limit})
        return [_memory_item_from_row(row) for row in rows], total

    async def _list_scored(
        self,
        auth: AuthContext,
        query: str,
        where: str,
        where_params: dict[str, Any],
        filters: RetrievalFilters,
        synonyms: dict[str, set[str]] | None = None,
    ) -> tuple[list[MemoryItem], int]:
        scan_query = f"""// scan_facts
        MATCH (f:Fact {{tenant_id: $tenant_id, user_id: $user_id}})
        WHERE {where}
        RETURN f.id AS id, f.content AS content, f.metadata AS metadata
        LIMIT $cap
        """
        rows = await self._run(
            scan_query,
            {**_auth_params(auth), **where_params, "cap": _SCORING_FETCH_CAP},
        )
        results = [_memory_item_from_row(row) for row in rows]
        results = [item for item in results if _matches_filters(item, filters)]
        results = [item for item in results if _query_matches_item(query, item, synonyms)]
        results.sort(
            key=lambda item: (
                _query_score(query, item, synonyms),
                item.metadata.updated,
                item.metadata.reinforcement_score,
            ),
            reverse=True,
        )
        results = _trim_by_query_score(query, results, synonyms)
        total = len(results)
        start = filters.offset
        return results[start : start + filters.limit], total

    async def get_entity(self, auth: AuthContext, entity_id: str) -> Entity | None:
        query = """// get_entity
        MATCH (e:Entity {tenant_id: $tenant_id, user_id: $user_id, id: $entity_id})
        OPTIONAL MATCH (e)-[:HAS_FACT]->(f:Fact {tenant_id: $tenant_id, user_id: $user_id})
        RETURN e.id AS id, e.name AS name, collect({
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
            name=rows[0].get("name") or entity_id,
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
        query = f"""// get_related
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

    async def add_relationships(self, auth: AuthContext, triples: list[RelationshipTriple]) -> None:
        for triple in triples:
            relationship = _safe_relationship(triple.relationship)
            query = f"""// add_relationship
            MERGE (a:Entity {{tenant_id: $tenant_id, user_id: $user_id, id: $source_id}})
            MERGE (b:Entity {{tenant_id: $tenant_id, user_id: $user_id, id: $target_id}})
            MERGE (a)-[r:{relationship}]->(b)
            SET r.properties = $properties
            """
            params = triple.model_dump(mode="json")
            params["properties"] = json.dumps(params.get("properties") or {})
            await self._run(query, {**_auth_params(auth), **params})

    async def store_proposal(self, auth: AuthContext, proposal: MemoryProposal) -> MemoryProposal:
        query = """// store_proposal
        MERGE (p:Proposal {tenant_id: $tenant_id, user_id: $user_id, id: $id})
        SET p.data = $data, p.updated_at = datetime()
        """
        await self._run(
            query,
            {
                **_auth_params(auth),
                "id": proposal.id,
                "data": json.dumps(proposal.model_dump(mode="json")),
            },
        )
        return proposal

    async def get_proposal(self, auth: AuthContext, proposal_id: str) -> MemoryProposal | None:
        query = """// get_proposal
        MATCH (p:Proposal {tenant_id: $tenant_id, user_id: $user_id, id: $id})
        RETURN p.data AS data
        """
        rows = await self._run(query, {**_auth_params(auth), "id": proposal_id})
        if not rows:
            return None
        return MemoryProposal.model_validate(_json_value(rows[0]["data"]))

    async def apply_proposal(
        self, auth: AuthContext, request: ApplyMemoryUpdateRequest
    ) -> list[MemoryItem]:
        proposal = await self.get_proposal(auth, request.proposal_id)
        if not proposal:
            raise KeyError(request.proposal_id)
        created: list[MemoryItem] = []
        for new_item in items_from_apply_request(proposal, request):
            created.append(await self.upsert_item(auth, new_item))
        return created

    async def _write_fact(self, auth: AuthContext, item: MemoryItem) -> None:
        query = """// upsert_fact
        MERGE (f:Fact {tenant_id: $tenant_id, user_id: $user_id, id: $id})
        SET f.content = $content,
            f.metadata = $metadata,
            f.version = $version,
            f.version_status = $version_status,
            f.type = $type,
            f.category = $category,
            f.privacy = $privacy,
            f.memory_role = $memory_role,
            f.confidence = $confidence,
            f.tags = $tags,
            f.reinforcement_score = $reinforcement_score,
            f.updated = $updated,
            f.updated_at = datetime()
        """
        await self._run(query, _fact_params(auth, item))
        if item.metadata.entity_ids:
            link_query = """// link_entities
            MATCH (f:Fact {tenant_id: $tenant_id, user_id: $user_id, id: $id})
            UNWIND $entity_ids AS entity_id
            MERGE (e:Entity {tenant_id: $tenant_id, user_id: $user_id, id: entity_id})
            ON CREATE SET e.name = entity_id
            MERGE (e)-[:HAS_FACT]->(f)
            """
            await self._run(
                link_query,
                {**_auth_params(auth), "id": item.id, "entity_ids": item.metadata.entity_ids},
            )

    async def _write_fact_version(self, auth: AuthContext, superseded: MemoryItem) -> None:
        query = """// insert_fact_version
        MATCH (f:Fact {tenant_id: $tenant_id, user_id: $user_id, id: $id})
        CREATE (v:FactVersion {
            tenant_id: $tenant_id, user_id: $user_id, id: $id,
            version: $version, content: $content, metadata: $metadata,
            version_status: $version_status
        })
        MERGE (f)-[:PREVIOUS_VERSION]->(v)
        """
        await self._run(
            query,
            {
                **_auth_params(auth),
                "id": superseded.id,
                "version": superseded.metadata.version,
                "content": superseded.content,
                "metadata": json.dumps(superseded.metadata.model_dump(mode="json")),
                "version_status": superseded.metadata.version_status,
            },
        )

    async def _run(self, query: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        records, _, _ = await self._driver.execute_query(
            query,
            params,
            database_=self._database,
        )
        return [record.data() for record in records]


def build_list_where(filters: RetrievalFilters) -> tuple[str, dict[str, Any]]:
    """Build the Cypher WHERE clause (and params) for a Fact listing. Pure/testable."""
    clauses = ["f.version_status = 'current'"]
    params: dict[str, Any] = {}
    if filters.type is not None:
        clauses.append("f.type = $f_type")
        params["f_type"] = filters.type
    if filters.category is not None:
        clauses.append("f.category = $f_category")
        params["f_category"] = filters.category
    if filters.confidence is not None:
        clauses.append("f.confidence = $f_confidence")
        params["f_confidence"] = str(filters.confidence)
    if filters.privacy is not None:
        clauses.append("f.privacy = $f_privacy")
        params["f_privacy"] = str(filters.privacy)
    if filters.memory_role is not None:
        clauses.append("f.memory_role = $f_memory_role")
        params["f_memory_role"] = str(filters.memory_role)
    if not filters.include_private:
        clauses.append("f.privacy IN ['public', 'internal']")
    if not filters.include_archived:
        clauses.append("f.memory_role <> 'archive'")
    if filters.tags:
        clauses.append("all(t IN $f_tags WHERE t IN f.tags)")
        params["f_tags"] = list(filters.tags)
    return " AND ".join(clauses), params


def _auth_params(auth: AuthContext) -> dict[str, str]:
    return {"tenant_id": auth.tenant_id, "user_id": auth.user_id}


def _fact_params(auth: AuthContext, item: MemoryItem) -> dict[str, Any]:
    md = item.metadata
    return {
        **_auth_params(auth),
        "id": item.id,
        "content": item.content,
        "metadata": json.dumps(md.model_dump(mode="json")),
        "version": md.version,
        "version_status": str(md.version_status),
        "type": md.type,
        "category": md.category,
        "privacy": str(md.privacy),
        "memory_role": str(md.memory_role),
        "confidence": str(md.confidence),
        "tags": list(md.tags),
        "reinforcement_score": md.reinforcement_score,
        "updated": md.updated.isoformat(),
    }


def _safe_relationship(value: str) -> str:
    cleaned = "".join(char.upper() if char.isalnum() else "_" for char in value)
    return cleaned.strip("_") or "RELATED_TO"


def _memory_item_from_row(row: dict[str, Any]) -> MemoryItem:
    return MemoryItem(id=row["id"], content=row["content"], metadata=_json_value(row["metadata"]))


def _json_value(value: Any) -> Any:
    if isinstance(value, str):
        return json.loads(value)
    return value


def _json_object(value: Any) -> dict[str, Any]:
    if isinstance(value, str):
        parsed = json.loads(value)
        return parsed if isinstance(parsed, dict) else {}
    return value if isinstance(value, dict) else {}
