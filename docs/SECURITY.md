# Security

## Auth

HTTP deployments validate a static Kokoro bearer secret and keep `CLERK_SECRET_KEY` server-side to confirm the configured Clerk admin user exists. Stdio local development can use `EnvAuthProvider`; do not use env auth in hosted production.

## Tenant Isolation

The server derives `tenant_id`, `user_id`, and Pinecone namespace from server-side config after the bearer secret is accepted. Clients never choose their own scope. Neo4j queries are parameterized with tenant and user.

## Privacy Routing

Privacy routing runs before egress:

- public/internal plus always-on/retrievable can use OpenAI embeddings, Pinecone, and Groq.
- private/sensitive/gated defaults to graph-only.
- `KOKORO_PRIVATE_VECTOR_STRATEGY=hosted` explicitly allows private/sensitive/gated content to use hosted embeddings and Pinecone, but still blocks hosted LLM synthesis for those retrieved items.
- `KOKORO_PRIVATE_VECTOR_STRATEGY=local` keeps private/sensitive/gated vectorization local.
- archive is excluded from default retrieval.

## Secrets

Do not commit secrets. In Cloud Run, inject API keys, `CLERK_SECRET_KEY`, `KOKORO_MCP_SHARED_SECRET`, and connection strings from Secret Manager into environment variables.

## Right To Erasure

Use `delete_context` to delete the canonical graph item and remove vectors from both hosted and local vector backends.
