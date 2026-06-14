# Security

## Auth

HTTP deployments validate Clerk-issued JWTs through JWKS, issuer, audience, expiry, and authorized-party checks. Stdio local development can use `EnvAuthProvider`; do not use env auth in hosted production.

## Tenant Isolation

The server derives `tenant_id`, `user_id`, and Pinecone namespace from the authenticated token. Clients never choose their own scope. Neo4j queries are parameterized with tenant and user.

## Privacy Routing

Privacy routing runs before egress:

- public/internal plus always-on/retrievable can use OpenAI embeddings, Pinecone, and Groq.
- private/sensitive/gated defaults to graph-only in hosted mode.
- archive is excluded from default retrieval.

## Secrets

Do not commit secrets. In Cloud Run, inject API keys and connection strings from Secret Manager into environment variables.

## Right To Erasure

Use `delete_context` to delete the canonical graph item and remove vectors from both hosted and local vector backends.
