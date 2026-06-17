# Decisions

## 2026-06-14: Python and FastMCP

Use Python 3.11+ with the official MCP Python SDK, pinned to `mcp>=1.27,<2` because SDK v2 is still alpha.

## 2026-06-14: Hosted Private Vectors

Hosted Cloud Run defaults private, sensitive, and gated content to `graph_only`. The content is stored canonically in Neo4j but is not embedded through OpenAI, not upserted to Pinecone, and not sent to Groq. Local stdio can opt into `KOKORO_PRIVATE_VECTOR_STRATEGY=local`, which uses local hash embeddings plus the local vector backend.

`KOKORO_PRIVATE_VECTOR_STRATEGY=hosted` is an explicit opt-in for deployments that accept hosted private embeddings and Pinecone indexing. In that mode Neo4j remains canonical, Pinecone stores vector metadata without raw memory content, and private/sensitive/gated retrieval still disables hosted LLM synthesis.

## 2026-06-14: Explicit Apply and Delete Tools

The master spec requires staged proposals and hard delete, but the original tool table did not name public tools for those workflows. Kokoro exposes `apply_memory_update` for accept/reject/keep-both decisions and `delete_context` for right-to-erasure.

## 2026-06-14: In-Memory Backend for CI

The CI/default local backend is in-memory so the test suite is deterministic and does not require live SaaS credentials. Neo4j, Pinecone, OpenAI, and Groq adapters are production paths selected by environment variables.

## 2026-06-14: Antigravity Config Location

The public Antigravity site was not text-extractable during planning. Kokoro ships generic MCP JSON templates under `clients/antigravity/`; verify the current Antigravity UI/path before marking an Antigravity install complete.
