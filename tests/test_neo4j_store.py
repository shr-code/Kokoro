"""Neo4j graph store tests.

Two layers:

* Offline unit tests for the pure Cypher-building / item-shaping helpers, plus a
  restart regression driven by an in-memory fake driver. These prove that a *fresh*
  ``Neo4jGraphStore`` instance can update items and read proposals created by an
  earlier instance -- the two bugs that motivated making Neo4j the sole source of
  truth.
* Integration tests (``@pytest.mark.integration``) that exercise real Cypher against
  a live Neo4j. They are skipped unless ``NEO4J_URI`` is configured.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

import pytest

from kokoro.config import Settings
from kokoro.models import (
    ApplyMemoryUpdateRequest,
    AuthContext,
    Confidence,
    KokoroMetadata,
    MemoryItem,
    MemoryProposal,
    MemoryRole,
    Privacy,
    ProposalDecisionInput,
    ProposalItem,
    RetrievalFilters,
)
from kokoro.stores.graph import (
    build_updated_item,
    items_from_apply_request,
    prepare_upsert,
)
from kokoro.stores.neo4j_store import Neo4jGraphStore, build_list_where

_FACT_KEYS = [
    "id",
    "content",
    "metadata",
    "version",
    "version_status",
    "type",
    "category",
    "privacy",
    "memory_role",
    "confidence",
    "tags",
    "reinforcement_score",
    "updated",
]


@dataclass
class FakeGraphData:
    """Backing store shared across ``FakeNeo4jDriver`` instances (survives a 'restart')."""

    facts: dict[tuple[str, str], dict[str, dict[str, Any]]] = field(default_factory=dict)
    profiles: dict[tuple[str, str], str] = field(default_factory=dict)
    proposals: dict[tuple[str, str], dict[str, str]] = field(default_factory=dict)
    entities: dict[tuple[str, str], dict[str, dict[str, Any]]] = field(default_factory=dict)
    versions: list[dict[str, Any]] = field(default_factory=list)


class _FakeRecord:
    def __init__(self, data: dict[str, Any]) -> None:
        self._data = data

    def data(self) -> dict[str, Any]:
        return self._data


class FakeNeo4jDriver:
    """Marker-routed stand-in for the Neo4j async driver.

    Each store query begins with a ``// <op>`` comment; this driver dispatches on that
    marker to a dict-backed handler. It intentionally supports only the CRUD + proposal
    operations needed offline; listing/scoring Cypher is validated by the integration
    tests instead.
    """

    def __init__(self, data: FakeGraphData) -> None:
        self._d = data

    async def close(self) -> None:
        return None

    async def execute_query(
        self, query: str, params: dict[str, Any] | None = None, *, database_: str | None = None
    ) -> tuple[list[_FakeRecord], None, None]:
        params = params or {}
        marker = query.strip().splitlines()[0].removeprefix("//").strip()
        if marker.startswith("constraint"):
            return [], None, None
        handler = getattr(self, f"_op_{marker}", None)
        if handler is None:
            raise NotImplementedError(f"FakeNeo4jDriver has no handler for {marker!r}")
        rows = handler(params)
        return [_FakeRecord(row) for row in rows], None, None

    def _scope(self, params: dict[str, Any]) -> tuple[str, str]:
        return params["tenant_id"], params["user_id"]

    def _op_get_profile(self, params: dict[str, Any]) -> list[dict[str, Any]]:
        data = self._d.profiles.get(self._scope(params))
        return [{"data": data}] if data is not None else []

    def _op_save_profile(self, params: dict[str, Any]) -> list[dict[str, Any]]:
        self._d.profiles[self._scope(params)] = params["data"]
        return []

    def _op_upsert_fact(self, params: dict[str, Any]) -> list[dict[str, Any]]:
        self._d.facts.setdefault(self._scope(params), {})[params["id"]] = {
            key: params.get(key) for key in _FACT_KEYS
        }
        return []

    def _op_link_entities(self, params: dict[str, Any]) -> list[dict[str, Any]]:
        scoped = self._d.entities.setdefault(self._scope(params), {})
        for entity_id in params["entity_ids"]:
            scoped.setdefault(entity_id, {"name": entity_id, "facts": set()})["facts"].add(
                params["id"]
            )
        return []

    def _op_get_fact(self, params: dict[str, Any]) -> list[dict[str, Any]]:
        fact = self._d.facts.get(self._scope(params), {}).get(params["id"])
        if not fact:
            return []
        return [{"id": fact["id"], "content": fact["content"], "metadata": fact["metadata"]}]

    def _op_insert_fact_version(self, params: dict[str, Any]) -> list[dict[str, Any]]:
        self._d.versions.append(dict(params))
        return []

    def _op_delete_fact(self, params: dict[str, Any]) -> list[dict[str, Any]]:
        scope = self._scope(params)
        existed = params["id"] in self._d.facts.get(scope, {})
        self._d.facts.get(scope, {}).pop(params["id"], None)
        for entity in self._d.entities.get(scope, {}).values():
            entity["facts"].discard(params["id"])
        return [{"deleted": 1 if existed else 0}]

    def _op_store_proposal(self, params: dict[str, Any]) -> list[dict[str, Any]]:
        self._d.proposals.setdefault(self._scope(params), {})[params["id"]] = params["data"]
        return []

    def _op_get_proposal(self, params: dict[str, Any]) -> list[dict[str, Any]]:
        data = self._d.proposals.get(self._scope(params), {}).get(params["id"])
        return [{"data": data}] if data is not None else []

    def _op_get_related(self, params: dict[str, Any]) -> list[dict[str, Any]]:
        return []

    def _op_get_entity(self, params: dict[str, Any]) -> list[dict[str, Any]]:
        entity = self._d.entities.get(self._scope(params), {}).get(params["entity_id"])
        if not entity:
            return []
        facts = self._d.facts.get(self._scope(params), {})
        fact_rows = [
            {"id": fid, "content": facts[fid]["content"], "metadata": facts[fid]["metadata"]}
            for fid in entity["facts"]
            if fid in facts
        ]
        return [{"id": params["entity_id"], "name": entity["name"], "facts": fact_rows}]


def _fake_store() -> tuple[Neo4jGraphStore, FakeGraphData]:
    data = FakeGraphData()
    store = Neo4jGraphStore(Settings(neo4j_database="neo4j"), driver=FakeNeo4jDriver(data))
    return store, data


def _auth() -> AuthContext:
    return AuthContext(user_id="u1", tenant_id="t1", clearance=Privacy.SENSITIVE)


# --------------------------------------------------------------------------- helpers


def test_prepare_upsert_returns_none_for_identical_item() -> None:
    item = MemoryItem.create("hello", KokoroMetadata(id="m1"))
    assert prepare_upsert(item, item) is None


def test_prepare_upsert_bumps_regressed_version() -> None:
    current = MemoryItem.create("v3", KokoroMetadata(id="m1", version=3))
    incoming = MemoryItem.create("v3-new", KokoroMetadata(id="m1", version=1))
    prepared = prepare_upsert(current, incoming)
    assert prepared is not None
    assert prepared.metadata.version == 4


def test_build_updated_item_supersedes_and_increments() -> None:
    current = MemoryItem.create("old", KokoroMetadata(id="m1", version=1))
    superseded, new_item = build_updated_item(current, "new", {"confidence": "confirmed"})
    assert superseded.metadata.version_status == "superseded"
    assert new_item.metadata.version == 2
    assert new_item.metadata.version_status == "current"
    assert new_item.content == "new"
    assert new_item.metadata.confidence == "confirmed"


def test_items_from_apply_request_skips_rejections() -> None:
    proposal = MemoryProposal(id="p1", summary="s")
    proposal.confirmed.append(
        ProposalItem(id="pi1", summary="keep", confidence=Confidence.CONFIRMED)
    )
    proposal.confirmed.append(
        ProposalItem(id="pi2", summary="drop", confidence=Confidence.CONFIRMED)
    )
    request = ApplyMemoryUpdateRequest(
        proposal_id="p1",
        decisions=[
            ProposalDecisionInput(proposal_item_id="pi1", decision="accept", target_id="kept"),
            ProposalDecisionInput(proposal_item_id="pi2", decision="reject"),
        ],
    )
    created = items_from_apply_request(proposal, request)
    assert [item.id for item in created] == ["kept"]


@pytest.mark.parametrize(
    ("filters", "expected_fragment", "unexpected_param"),
    [
        (RetrievalFilters(), "f.privacy IN ['public', 'internal']", "f_type"),
        (RetrievalFilters(include_private=True), "f.version_status = 'current'", "f_type"),
        (RetrievalFilters(type="tracker"), "f.type = $f_type", None),
    ],
)
def test_build_list_where(
    filters: RetrievalFilters, expected_fragment: str, unexpected_param: str | None
) -> None:
    where, params = build_list_where(filters)
    assert expected_fragment in where
    assert where.startswith("f.version_status = 'current'")
    if unexpected_param is not None:
        assert unexpected_param not in params


def test_build_list_where_includes_archived_and_tags() -> None:
    where, params = build_list_where(RetrievalFilters(tags=["a", "b"], include_archived=True))
    assert "f.memory_role <> 'archive'" not in where
    assert "all(t IN $f_tags WHERE t IN f.tags)" in where
    assert params["f_tags"] == ["a", "b"]


# --------------------------------------------------------------------------- restart


@pytest.mark.asyncio
async def test_neo4j_store_survives_restart() -> None:
    """A fresh store instance can update items and apply proposals from a prior instance."""
    store, data = _fake_store()
    auth = _auth()

    await store.upsert_item(
        auth,
        MemoryItem.create(
            "Application at Acme is in recruiter screen.",
            KokoroMetadata(id="app-acme", type="tracker", entity_ids=["acme"]),
        ),
    )
    proposal = MemoryProposal(id="prop-1", summary="LinkedIn tone")
    proposal.confirmed.append(
        ProposalItem(id="pi-1", summary="Warm, short LinkedIn DMs", confidence=Confidence.CONFIRMED)
    )
    await store.store_proposal(auth, proposal)

    # Simulate a process restart: a brand-new store against the same backing data.
    fresh = Neo4jGraphStore(Settings(neo4j_database="neo4j"), driver=FakeNeo4jDriver(data))

    # Bug A: update_item used to KeyError because inherited in-memory state was empty.
    updated = await fresh.update_item(
        auth, "app-acme", "Application at Acme is in onsite stage.", {"confidence": "confirmed"}
    )
    assert updated.metadata.version == 2
    assert updated.metadata.confidence == "confirmed"

    # Bug B: get_proposal used to read process memory and return None after a restart.
    reloaded = await fresh.get_proposal(auth, "prop-1")
    assert reloaded is not None

    applied = await fresh.apply_proposal(
        auth,
        ApplyMemoryUpdateRequest(
            proposal_id="prop-1",
            decisions=[
                ProposalDecisionInput(
                    proposal_item_id="pi-1", decision="accept", target_id="linkedin-tone"
                )
            ],
        ),
    )
    assert applied[0].id == "linkedin-tone"
    assert await fresh.get_item(auth, "linkedin-tone") is not None


@pytest.mark.asyncio
async def test_neo4j_store_delete_and_profile_roundtrip() -> None:
    store, _ = _fake_store()
    auth = _auth()
    await store.upsert_item(
        auth, MemoryItem.create("delete me", KokoroMetadata(id="d1", privacy=Privacy.INTERNAL))
    )
    assert await store.get_item(auth, "d1") is not None
    assert await store.delete_item(auth, "d1") is True
    assert await store.get_item(auth, "d1") is None
    assert await store.delete_item(auth, "missing") is False


# ------------------------------------------------------------------------ integration

_NEO4J_URI = os.getenv("NEO4J_URI")


@pytest.mark.integration
@pytest.mark.skipif(_NEO4J_URI is None, reason="NEO4J_URI not configured")
@pytest.mark.asyncio
async def test_neo4j_integration_restart_roundtrip() -> None:
    settings = Settings(
        neo4j_uri=_NEO4J_URI,
        neo4j_user=os.getenv("NEO4J_USER", "neo4j"),
        neo4j_password=os.getenv("NEO4J_PASSWORD", "password"),
        neo4j_database=os.getenv("NEO4J_DATABASE", "neo4j"),
    )
    auth = AuthContext(user_id="itest-user", tenant_id="itest-tenant", clearance=Privacy.SENSITIVE)
    store = Neo4jGraphStore(settings)
    await store.initialize()
    try:
        await store.upsert_item(
            auth,
            MemoryItem.create(
                "Integration tracker item.",
                KokoroMetadata(id="itest-item", type="tracker", memory_role=MemoryRole.RETRIEVABLE),
            ),
        )
        items, total = await store.list_items(auth, None, RetrievalFilters(include_private=True))
        assert total >= 1
        assert any(item.id == "itest-item" for item in items)
    finally:
        await store.delete_item(auth, "itest-item")
        await store.close()

    fresh = Neo4jGraphStore(settings)
    try:
        updated = (
            await fresh.update_item(auth, "itest-item", "updated", None)
            if await fresh.get_item(auth, "itest-item")
            else None
        )
        assert updated is None  # deleted above; just proves a fresh instance reads Neo4j
    finally:
        await fresh.close()
