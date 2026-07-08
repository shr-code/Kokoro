# Decisions

## 2026-07-08: Performance and hardening (Phase 6)

Auth: `ClerkAuthProvider` caches successful verifications for 300s keyed by token hash, so the
Clerk `GET /users/{id}` round-trip is not repeated on every tool call; it shares one
`httpx.AsyncClient` for its lifetime, closed on shutdown via `AuthProvider.aclose()` in the
server lifespan. The TTL cache also collapses the double auth path — the transport
`TokenVerifier` and the per-tool `run_authed` both authenticate, but only the first pays the HTTP
cost. (Full identity reuse from `mcp.server.auth` is deferred to the Phase 7 JWT work, which
introduces claim→identity mapping.)

Event loop: the synchronous Pinecone gRPC `upsert`/`query`/`delete` calls are wrapped in
`asyncio.to_thread` so they no longer block the loop. Explicit timeouts
(`KOKORO_EXTERNAL_TIMEOUT_SECONDS`, default 30s) are applied to the OpenAI, Groq, and Neo4j
clients; Neo4j managed transactions already retry transient read failures.

Throughput/limits: `reindex_vectors` (and the migration script, which delegates to it) now embed
in batches of 64 while `_index_item` stays single. A per-caller in-process sliding-window rate
limiter enforces `RATE_LIMIT_PER_MINUTE` (breach raises `RateLimitError`, surfaced as a tool
error); `store_context`/`ingest_conversation` reject content over `KOKORO_MAX_CONTENT_CHARS`
(default 100k) with `error_code=too_large`. `FileIngestionAdapter` now requires a
`KOKORO_INGEST_ROOT` and refuses paths outside it (and stays unwired from tools).

Ops: multi-stage, non-root Dockerfile with a `HEALTHCHECK` hitting a new `/healthz` Starlette
route; `cloudrun.yaml` pins `maxScale: "1"` (commented) while the rate limiter and vocabulary
cache are per-instance; CI adds a Docker build job and a pytest coverage report.

## 2026-07-08: MCP protocol quality and server split (Phase 5)

`server.py` is now a thin assembler: tool registrations moved to `kokoro/tools/`
(`memory_tools`, `graph_tools`, `admin_tools`) and resources/prompts to `kokoro/resources/`
(`definitions`, `prompts`), each exposing `register(mcp, service)`. Shared auth/context helpers
live in `kokoro/tools/_helpers.py`.

Tools now return their Pydantic models (`ToolResult`/`QueryResult`) so FastMCP publishes real
output schemas, and carry annotations (`readOnlyHint` for the read tools, `destructiveHint` for
`delete_context`/`reindex_vectors`, `idempotentHint` for `update_context`/`delete_context`).
`reindex_vectors` is exposed as a tool with the `confirm_hosted_private` gate and `dry_run=True`
default; it and `ingest_conversation` report progress via `ctx.report_progress`.

Resources are static (non-parameterized) URIs returning `application/json` via `json.dumps` and
call the service layer directly. FastMCP only lists parameterless functions as static resources,
so resource handlers obtain the caller identity through `mcp.get_context()` (falling back to the
configured local identity when there is no active request) rather than a `ctx` parameter. Added
prompts: `remember`, `recall`, `onboarding-interview`, `review-proposals`.

`export_context_pack` now uses `agent_name` (an agent-specific usage-rules header). FastMCP has no
`version` kwarg, so the package `__version__` is set on `mcp._mcp_server.version` after
construction so the initialize response advertises it.

## 2026-07-08: Logging, tool error model, fail-fast config (Phase 4)

Logging: a single `kokoro` logger namespace configured by `configure_logging(level)` (wired to
`KOKORO_LOG_LEVEL`) with a `timestamp level logger message` format; callers embed `key=value`
extras. Only ids/tiers/destinations/counts are logged, never content or secrets. `build_container`
logs a startup config summary (env, strict, store, vector strategy, auth provider, resolved
backend types).

Tool error model: service methods no longer raise raw `KeyError`/`ValueError` for domain errors.
Missing ids/proposals and the hosted-private reindex gate return `ToolResult(ok=False,
data={"error_code": "not_found" | "invalid_request" | "confirmation_required", ...})`. Exceptions
are reserved for programming/infra failures. `KokoroTokenVerifier.verify_token` distinguishes
`AuthError` (logged at info) from unexpected exceptions (logged with traceback), both returning
`None` so failures don't leak.

Fail-fast providers: when `KOKORO_ENV=production` or `KOKORO_STRICT_PROVIDERS=true`, missing
Pinecone/OpenAI credentials raise at startup instead of silently degrading to ephemeral local
backends (the previous silent behavior made "hosted" vectors disappear on restart). Non-production
logs a WARNING per fallback. Groq stays optional (extractive fallback) in both modes.

Config hygiene: removed `sse` from `server.TransportName`; `.env.example` aligned with `Settings`
(added `RATE_LIMIT_PER_MINUTE`, `KOKORO_AUTO_INCLUDE_PRIVATE`, `KOKORO_CLERK_CLEARANCE`,
`KOKORO_STRICT_PROVIDERS`; `KOKORO_AUTH_PROVIDER` default aligned to `env`). The audit's assumed
orphan `CLERK_ISSUER`/`CLERK_JWKS_URL`/`CLERK_AUTHORIZED_PARTIES` keys did not exist in
`.env.example`, so nothing was dropped.

## 2026-07-08: Private read-scope is opt-in, and recorded (Phase 3)

The orchestrator used to silently flip `include_private=True` whenever a query contained a
keyword marker (for a SENSITIVE-clearance caller). That silent escalation is removed. Escalation
now requires the new `kokoro_auto_include_private` setting (default **false**) AND a caller who
already holds SENSITIVE clearance AND a query hit on the profile's `private_query_markers`. When
the engine escalates, it records `private_scope_used=true` on the `QueryResult` so clients can see
that private memory was consulted.

Clearance is made meaningful: `EnvAuthProvider` keeps SENSITIVE; `ClerkAuthProvider` derives its
clearance from the new `KOKORO_CLERK_CLEARANCE` setting (default `sensitive`) so hosted
deployments can pin callers to a lower tier. `config.py` imports `Privacy` from `models.py` (no
cycle: models imports nothing from kokoro).

Audit logging (formalized in Phase 4) is added for every write-time privacy routing decision
(`service._index_item`) and every `include_private` read (`orchestrator.query`), logging
ids/tiers/destinations/flags only — never memory content.

## 2026-07-07: Personal vocabulary lives in the profile (Phase 2)

The retrieval engine used to hardcode personal names (specific people) and topics (specific
foods, plants, hobbies, activities) in `service._normalize_metadata`, the orchestrator's
`graph_markers` / `_PRIVATE_QUERY_MARKERS`, and `graph._expand_token`. That personal data now
lives in `Profile.vocabulary` (`ProfileVocabulary`: `entity_aliases`, `tag_rules`,
`synonym_groups`, `graph_query_markers`, `private_query_markers`) and is seeded through
onboarding (`OnboardingAnswers.vocabulary`).

`normalize_metadata`, `RetrievalOrchestrator._select_mode` / `_effective_filters`, and the
store's token expansion (`_expand_token`) are now pure functions parameterized by vocabulary.
`kokoro.vocabulary` holds only *generic, non-personal* defaults (relationship/tracker/pipeline/
status and preference terms) and unions them with the caller's profile, so a profile carries only
the personal parts. Preference/wishlist cues (love/like/prefer/want) stay generic because they
describe the shape of a statement, not who/what it is about. `grep -rE
'shraddha|sachin|kalyani|venus|succulent' src/` returns nothing.

A `VocabularyCache` (per-auth-scope, 30s TTL) loads a caller's vocabulary so a profile graph
read is not incurred on every store/query call; it is invalidated on onboarding. Synonyms are
threaded into the store's `search_items`/`list_items` (new optional `synonyms` arg) so query-time
token expansion is profile-driven rather than hardcoded.

## 2026-07-07: Neo4j is the sole source of truth (Phase 1)

`Neo4jGraphStore` no longer inherits from `InMemoryGraphStore`; it implements `GraphStore`
directly with Cypher only and holds no per-process state. This fixes two restart bugs: (a)
`update_item` crashed with `KeyError` because the inherited in-memory dicts were empty after a
restart even though the item existed in Neo4j; (b) `get_proposal` read only process memory, so
`apply_memory_update` failed for proposals staged before a restart. Superseded item versions are
persisted as `:FactVersion` nodes chained off the current `:Fact` via `PREVIOUS_VERSION`.

Filterable metadata (`type`, `category`, `privacy`, `memory_role`, `confidence`, `tags`,
`reinforcement_score`, `updated`) is promoted to top-level `:Fact` properties so listing filters
and pagination (`SKIP`/`LIMIT`) run in Cypher. When a text query is present, scoring stays in
Python but the fetched set is bounded by `_SCORING_FETCH_CAP` (500 rows) rather than the previous
unbounded `MATCH ... RETURN`. Uniqueness constraints on `(tenant_id, user_id, id)` for `Fact`,
`Entity`, `Proposal` and `(tenant_id, user_id)` for `Profile` are created via `initialize()`,
invoked from the FastMCP lifespan, which also closes the driver on shutdown.

Shared, backend-agnostic logic (profile derivation, upsert version-bump, update supersede,
proposal flattening/apply) lives in `stores/graph.py` module functions used by both stores, so the
in-memory backend stays the offline CI backend and the Cypher builders are unit-testable. The
Neo4j `execute_query` seam is injectable, enabling an offline restart-regression test via a fake
driver; real Cypher is covered by `@pytest.mark.integration` tests gated on `NEO4J_URI`.

## 2026-07-07: list_memory pagination is post-filter (Phase 1)

`list_items` applies privacy/archive/version filtering *before* it paginates, so the returned page
and `total` describe the same visible set. `service.list_memory` computes `total`/`next_offset`
from that post-filter page and no longer re-applies `can_retrieve`, removing the previous
double-enforcement where privacy filtering ran after slicing (which could make pages overlap or
undercount). Privacy is still guaranteed: `_effective_graph_filters` forces `include_private=False`
unless the caller's clearance is `SENSITIVE`, and the store drops private items when
`include_private` is False.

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
