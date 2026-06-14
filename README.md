# Kokoro

Kokoro is a privacy-routed MCP memory server for user-specific context. It stores canonical truth and structure in Neo4j, stores hosted semantic vectors in Pinecone, and keeps private/sensitive/gated content out of hosted third parties by default.

## Quickstart

```bash
uv venv
uv pip install -e ".[dev]"
uv run python3 -m kokoro.server --transport stdio
```

Local development defaults to:

- `KOKORO_AUTH_PROVIDER=env`
- `KOKORO_STORE_BACKEND=memory`
- local hash embeddings for tests and offline use
- graph-only private vectors unless `KOKORO_PRIVATE_VECTOR_STRATEGY=local`

## Tools

Kokoro exposes:

- `onboard`
- `get_profile`
- `store_context`
- `query_context`
- `update_context`
- `correct_context`
- `search_memory`
- `get_entity`
- `get_related`
- `propose_memory_update`
- `apply_memory_update`
- `ingest_conversation`
- `export_context_pack`
- `delete_context`
- `ping`

## Verification

```bash
uv run ruff check .
uv run black --check .
uv run mypy src
uv run pytest
```

Integration tests are marked with `@pytest.mark.integration` and require live Clerk, Neo4j, Pinecone, OpenAI, and Groq credentials.
