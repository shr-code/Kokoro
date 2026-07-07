#!/usr/bin/env bash
set -euo pipefail

SERVICE="${SERVICE:-kokoro}"
REPO="${REPO:-kokoro}"
REGION="${REGION:-us-central1}"
SERVICE_ACCOUNT_NAME="${SERVICE_ACCOUNT_NAME:-kokoro-runtime}"
IMAGE_TAG="${IMAGE_TAG:-latest}"
PRIVATE_VECTOR_STRATEGY="${KOKORO_PRIVATE_VECTOR_STRATEGY:-hosted}"
KOKORO_DEPLOY_ENV_FILE="${KOKORO_DEPLOY_ENV_FILE:-}"

if [[ -n "$KOKORO_DEPLOY_ENV_FILE" ]]; then
  if [[ ! -f "$KOKORO_DEPLOY_ENV_FILE" ]]; then
    echo "KOKORO_DEPLOY_ENV_FILE does not exist: $KOKORO_DEPLOY_ENV_FILE" >&2
    exit 1
  fi
  set -a
  # shellcheck disable=SC1090
  source "$KOKORO_DEPLOY_ENV_FILE"
  set +a
fi

require_command() {
  if ! command -v "$1" >/dev/null 2>&1; then
    echo "Missing required command: $1" >&2
    exit 1
  fi
}

require_env() {
  local name="$1"
  if [[ -z "${!name:-}" ]]; then
    echo "Missing required environment variable: $name" >&2
    exit 1
  fi
}

upsert_secret() {
  local name="$1"
  local value="$2"
  if [[ -z "$value" ]]; then
    return
  fi
  if ! gcloud secrets describe "$name" --project "$PROJECT_ID" >/dev/null 2>&1; then
    gcloud secrets create "$name" \
      --project "$PROJECT_ID" \
      --replication-policy=automatic
  fi
  printf "%s" "$value" | gcloud secrets versions add "$name" \
    --project "$PROJECT_ID" \
    --data-file=-
}

require_command gcloud
require_env PROJECT_ID
require_env CLERK_SECRET_KEY
require_env KOKORO_MCP_SHARED_SECRET
require_env KOKORO_CLERK_USER_ID
require_env NEO4J_URI
require_env NEO4J_USER
require_env NEO4J_PASSWORD
require_env NEO4J_DATABASE
require_env PINECONE_API_KEY
require_env OPENAI_API_KEY

gcloud config set project "$PROJECT_ID" >/dev/null

gcloud services enable \
  artifactregistry.googleapis.com \
  cloudbuild.googleapis.com \
  run.googleapis.com \
  secretmanager.googleapis.com \
  --project "$PROJECT_ID"

if ! gcloud artifacts repositories describe "$REPO" \
  --project "$PROJECT_ID" \
  --location "$REGION" >/dev/null 2>&1; then
  gcloud artifacts repositories create "$REPO" \
    --project "$PROJECT_ID" \
    --repository-format=docker \
    --location "$REGION"
fi

SERVICE_ACCOUNT_EMAIL="${SERVICE_ACCOUNT_NAME}@${PROJECT_ID}.iam.gserviceaccount.com"
if ! gcloud iam service-accounts describe "$SERVICE_ACCOUNT_EMAIL" \
  --project "$PROJECT_ID" >/dev/null 2>&1; then
  gcloud iam service-accounts create "$SERVICE_ACCOUNT_NAME" \
    --project "$PROJECT_ID" \
    --display-name "Kokoro Cloud Run runtime"
fi

gcloud projects add-iam-policy-binding "$PROJECT_ID" \
  --member "serviceAccount:${SERVICE_ACCOUNT_EMAIL}" \
  --role roles/secretmanager.secretAccessor \
  --condition=None >/dev/null

upsert_secret NEO4J_PASSWORD "$NEO4J_PASSWORD"
upsert_secret PINECONE_API_KEY "$PINECONE_API_KEY"
upsert_secret OPENAI_API_KEY "$OPENAI_API_KEY"
upsert_secret GROQ_API_KEY "${GROQ_API_KEY:-}"
upsert_secret CLERK_SECRET_KEY "$CLERK_SECRET_KEY"
upsert_secret KOKORO_MCP_SHARED_SECRET "$KOKORO_MCP_SHARED_SECRET"

IMAGE="${REGION}-docker.pkg.dev/${PROJECT_ID}/${REPO}/${SERVICE}:${IMAGE_TAG}"
gcloud builds submit --project "$PROJECT_ID" --tag "$IMAGE"

ENV_VARS=(
  "KOKORO_ENV=production"
  "KOKORO_TRANSPORT=streamable-http"
  "KOKORO_AUTH_PROVIDER=clerk"
  "KOKORO_STORE_BACKEND=neo4j"
  "KOKORO_PRIVATE_VECTOR_STRATEGY=${PRIVATE_VECTOR_STRATEGY}"
  "KOKORO_PUBLIC_URL=${KOKORO_PUBLIC_URL:-https://placeholder.invalid}"
  "KOKORO_CLERK_USER_ID=${KOKORO_CLERK_USER_ID}"
  "NEO4J_URI=${NEO4J_URI}"
  "NEO4J_USER=${NEO4J_USER}"
  "NEO4J_DATABASE=${NEO4J_DATABASE}"
  "PINECONE_INDEX=${PINECONE_INDEX:-kokoro}"
  "PINECONE_CLOUD=${PINECONE_CLOUD:-aws}"
  "PINECONE_REGION=${PINECONE_REGION:-us-east-1}"
  "OPENAI_EMBEDDING_MODEL=${OPENAI_EMBEDDING_MODEL:-text-embedding-3-small}"
  "OPENAI_EMBEDDING_DIMENSIONS=${OPENAI_EMBEDDING_DIMENSIONS:-1536}"
  "GROQ_MODEL=${GROQ_MODEL:-llama-3.1-8b-instant}"
)

[[ -n "${KOKORO_CLERK_TENANT_ID:-}" ]] && ENV_VARS+=(
  "KOKORO_CLERK_TENANT_ID=${KOKORO_CLERK_TENANT_ID}"
)
[[ -n "${CLERK_API_BASE_URL:-}" ]] && ENV_VARS+=("CLERK_API_BASE_URL=${CLERK_API_BASE_URL}")

SECRETS=(
  "CLERK_SECRET_KEY=CLERK_SECRET_KEY:latest"
  "KOKORO_MCP_SHARED_SECRET=KOKORO_MCP_SHARED_SECRET:latest"
  "NEO4J_PASSWORD=NEO4J_PASSWORD:latest"
  "PINECONE_API_KEY=PINECONE_API_KEY:latest"
  "OPENAI_API_KEY=OPENAI_API_KEY:latest"
)
[[ -n "${GROQ_API_KEY:-}" ]] && SECRETS+=("GROQ_API_KEY=GROQ_API_KEY:latest")

gcloud run deploy "$SERVICE" \
  --project "$PROJECT_ID" \
  --region "$REGION" \
  --image "$IMAGE" \
  --service-account "$SERVICE_ACCOUNT_EMAIL" \
  --allow-unauthenticated \
  --port 8000 \
  --set-env-vars "$(IFS=,; echo "${ENV_VARS[*]}")" \
  --set-secrets "$(IFS=,; echo "${SECRETS[*]}")"

SERVICE_URL="$(gcloud run services describe "$SERVICE" \
  --project "$PROJECT_ID" \
  --region "$REGION" \
  --format='value(status.url)')"

gcloud run services update "$SERVICE" \
  --project "$PROJECT_ID" \
  --region "$REGION" \
  --update-env-vars "KOKORO_PUBLIC_URL=${SERVICE_URL}" >/dev/null

echo "Kokoro deployed: ${SERVICE_URL}"
echo "MCP endpoint: ${SERVICE_URL}/mcp"
