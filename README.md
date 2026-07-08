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
- `list_memory`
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

Integration tests are marked with `@pytest.mark.integration` and are skipped unless the relevant
live credentials are configured (e.g. `NEO4J_URI`/`NEO4J_USER`/`NEO4J_PASSWORD` for the Neo4j
graph-store tests). The default suite runs fully offline against the in-memory/local backends.

## Selected settings

| Setting | Default | Purpose |
| --- | --- | --- |
| `KOKORO_LOG_LEVEL` | `INFO` | Log level for the `kokoro` logger namespace. |
| `KOKORO_STRICT_PROVIDERS` | `false` | When true (or `KOKORO_ENV=production`), missing Pinecone/OpenAI credentials fail at startup instead of falling back to ephemeral local backends. |
| `KOKORO_AUTO_INCLUDE_PRIVATE` | `false` | Allow query text to broaden retrieval to private scope (SENSITIVE callers only); surfaced as `private_scope_used` on the result. |
| `KOKORO_CLERK_CLEARANCE` | `sensitive` | Clearance granted to Clerk-authenticated callers. |
| `RATE_LIMIT_PER_MINUTE` | `120` | Per-token request budget (enforced in Phase 6). |
