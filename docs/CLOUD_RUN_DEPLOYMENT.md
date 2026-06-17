# Cloud Run Deployment

Kokoro runs on Cloud Run as a public MCP endpoint protected by Clerk bearer-token auth. Neo4j is the canonical store and Pinecone is the hosted vector store.

## Prerequisites

- Google Cloud SDK installed and authenticated.
- A GCP project with billing enabled.
- Clerk issuer/audience details.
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

export CLERK_ISSUER="https://..."
export CLERK_AUDIENCE="..."
export CLERK_JWKS_URL="https://.../.well-known/jwks.json"
export CLERK_AUTHORIZED_PARTIES="..."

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

`KOKORO_MCP_TOKEN` must be a Clerk JWT for the user/organization namespace you want Kokoro to read and write.

## Important Namespace Note

Local env-auth memories live under `local-tenant:local-user` unless overridden. Hosted Clerk auth reads from `tenant_id = org_id or user_id` and `user_id = Clerk sub`, so local data will not automatically appear in Cloud Run.

To reindex existing records after they exist in the target namespace:

```bash
KOKORO_AUTH_PROVIDER=env \
KOKORO_STORE_BACKEND=neo4j \
KOKORO_PRIVATE_VECTOR_STRATEGY=hosted \
KOKORO_LOCAL_USER_ID="<clerk-sub>" \
KOKORO_LOCAL_TENANT_ID="<clerk-org-id-or-sub>" \
uv run python scripts/reindex_vectors.py \
  --include-private \
  --confirm-hosted-private \
  --write
```

## Smoke Checks

- Unauthenticated request to `/mcp` should fail Kokoro auth.
- Authenticated Clerk request should run `ping`.
- `list_memory` with `include_private=true` should show records for the Clerk namespace.
- A private semantic query should retrieve private source item IDs while reporting no hosted LLM synthesis.
