# Deploy

## Local stdio

```bash
uv venv
uv pip install -e ".[dev]"
uv run python -m kokoro.server --transport stdio
```

Use `clients/mcp.json` or the IDE-specific local config for Codex, Cursor, Claude Code, Antigravity, or Kiro.

## Cloud Run

Kokoro is intended to run as one stateless Cloud Run service. Persistent state is external: Neo4j Aura and Pinecone.

Required GCP components:

- Cloud Run
- Artifact Registry
- Secret Manager
- IAM service account

Do not add GCS, Pub/Sub, Cloud Tasks, Firestore, Cloud SQL, or an app database for v1.

Use `docs/CLOUD_RUN_DEPLOYMENT.md` for the full deployment runbook. Minimal example:

```bash
gcloud artifacts repositories create kokoro --repository-format=docker --location=REGION
gcloud builds submit --tag REGION-docker.pkg.dev/PROJECT/kokoro/kokoro:latest
gcloud run deploy kokoro \
  --image REGION-docker.pkg.dev/PROJECT/kokoro/kokoro:latest \
  --region REGION \
  --service-account kokoro-runtime@PROJECT.iam.gserviceaccount.com \
  --allow-unauthenticated \
  --set-env-vars KOKORO_TRANSPORT=streamable-http,KOKORO_AUTH_PROVIDER=clerk,KOKORO_STORE_BACKEND=neo4j,KOKORO_PRIVATE_VECTOR_STRATEGY=hosted
```

Inject `CLERK_SECRET_KEY`, `KOKORO_MCP_SHARED_SECRET`, Neo4j, Pinecone, OpenAI, and Groq credentials from Secret Manager. For MCP clients that cannot use Google IAM, expose Cloud Run with `--allow-unauthenticated` and rely on Kokoro's static bearer-secret validation.

For production MCP clients, set `KOKORO_MCP_TOKEN` to the same random value stored as `KOKORO_MCP_SHARED_SECRET`. Kokoro maps that secret to the configured Clerk admin user on the server.

## AWS Mapping

Suggested equivalents only: Cloud Run to App Runner/ECS Fargate/Lambda, Artifact Registry to ECR, Secret Manager to AWS Secrets Manager, IAM to IAM, logging to CloudWatch.
