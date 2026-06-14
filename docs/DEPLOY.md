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

Example:

```bash
gcloud artifacts repositories create kokoro --repository-format=docker --location=REGION
gcloud builds submit --tag REGION-docker.pkg.dev/PROJECT/kokoro/kokoro:latest
gcloud run deploy kokoro \
  --image REGION-docker.pkg.dev/PROJECT/kokoro/kokoro:latest \
  --region REGION \
  --service-account kokoro-runtime@PROJECT.iam.gserviceaccount.com \
  --set-env-vars KOKORO_TRANSPORT=streamable-http,KOKORO_AUTH_PROVIDER=clerk,KOKORO_STORE_BACKEND=neo4j,KOKORO_PRIVATE_VECTOR_STRATEGY=graph_only
```

Inject Clerk, Neo4j, Pinecone, OpenAI, and Groq credentials from Secret Manager. Configure Cloud Run to require authenticated access at the platform edge where appropriate.

## AWS Mapping

Suggested equivalents only: Cloud Run to App Runner/ECS Fargate/Lambda, Artifact Registry to ECR, Secret Manager to AWS Secrets Manager, IAM to IAM, logging to CloudWatch.
