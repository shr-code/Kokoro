# Cloud Run Deployment

Kokoro runs on Cloud Run as a public MCP endpoint protected by a static Kokoro bearer secret. Kokoro keeps `CLERK_SECRET_KEY` server-side and uses it to validate the configured Clerk admin user. Neo4j is the canonical store and Pinecone is the hosted vector store.

## Prerequisites

- Google Cloud SDK installed and authenticated.
- A GCP project with billing enabled.
- Clerk secret key and the Clerk user ID Kokoro should run as.
- Neo4j Aura credentials.
- Pinecone API key.
- OpenAI API key for embeddings.
- Optional Groq API key for public/internal synthesis.

## Deploy

Set required values in your shell or load them from a local env file:

```bash
export PROJECT_ID="your-gcp-project"
export REGION="us-central1"
export SERVICE="kokoro"
export REPO="kokoro"

export CLERK_SECRET_KEY="sk_live_..."
export KOKORO_MCP_SHARED_SECRET="$(openssl rand -base64 32)"
export KOKORO_CLERK_USER_ID="user_..."
export KOKORO_CLERK_TENANT_ID="user_..."

export NEO4J_URI="neo4j+s://..."
export NEO4J_USER="..."
export NEO4J_PASSWORD="..."
export NEO4J_DATABASE="neo4j"

export PINECONE_API_KEY="..."
export PINECONE_INDEX="kokoro"
export PINECONE_CLOUD="aws"
export PINECONE_REGION="us-east-1"

export OPENAI_API_KEY="..."
export GROQ_API_KEY="..."
```

Then run:

```bash
scripts/deploy_cloud_run.sh
```

To load values from a local file instead:

```bash
KOKORO_DEPLOY_ENV_FILE=.env.production scripts/deploy_cloud_run.sh
```

The script enables required GCP APIs, creates Artifact Registry and the runtime service account if needed, stores secrets in Secret Manager, builds the container, deploys Cloud Run with `--allow-unauthenticated`, and updates `KOKORO_PUBLIC_URL` to the final Cloud Run URL.

## Runtime Settings

Production deployment uses:

```text
KOKORO_TRANSPORT=streamable-http
KOKORO_AUTH_PROVIDER=clerk
KOKORO_STORE_BACKEND=neo4j
KOKORO_PRIVATE_VECTOR_STRATEGY=hosted
```

`hosted` means private/sensitive memories are embedded and indexed in Pinecone, but retrieved private content is still not sent to hosted LLM synthesis.

## MCP Client

For production, set `KOKORO_MCP_TOKEN` to the static `KOKORO_MCP_SHARED_SECRET` stored in Secret Manager. There is no browser token portal in this simplified v1 flow.

Use:

```json
{
  "mcpServers": {
    "kokoro": {
      "type": "http",
      "url": "https://<cloud-run-url>/mcp",
      "headers": {
        "Authorization": "Bearer ${KOKORO_MCP_TOKEN}"
      }
    }
  }
}
```

`KOKORO_MCP_TOKEN` is not a Clerk JWT. It is the random Kokoro shared secret. Kokoro maps it to `KOKORO_CLERK_USER_ID` and optional `KOKORO_CLERK_TENANT_ID` after confirming the user exists through Clerk's Backend API.

## Important Namespace Note

Local env-auth memories live under `local-tenant:local-user` unless overridden. Hosted Clerk auth reads from `tenant_id = KOKORO_CLERK_TENANT_ID or KOKORO_CLERK_USER_ID` and `user_id = KOKORO_CLERK_USER_ID`, so local data will not automatically appear in Cloud Run.

To reindex existing records after they exist in the target namespace:

```bash
KOKORO_AUTH_PROVIDER=env \
KOKORO_STORE_BACKEND=neo4j \
KOKORO_PRIVATE_VECTOR_STRATEGY=hosted \
KOKORO_LOCAL_USER_ID="<kokoro-clerk-user-id>" \
KOKORO_LOCAL_TENANT_ID="<kokoro-clerk-tenant-id-or-user-id>" \
uv run python scripts/reindex_vectors.py \
  --include-private \
  --confirm-hosted-private \
  --write
```

## Smoke Checks

- Unauthenticated request to `/mcp` should fail Kokoro auth.
- Request with the wrong static bearer token should fail Kokoro auth.
- Request with the correct static bearer token should run `ping`.
- `list_memory` with `include_private=true` should show records for the configured Clerk namespace.
- A private semantic query should retrieve private source item IDs while reporting no hosted LLM synthesis.
