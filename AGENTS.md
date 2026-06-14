# Kokoro Agent Guide

## Repository Expectations

- Use Python 3.11+ and keep code type-hinted.
- Run `uv run ruff check .`, `uv run black --check .`, `uv run mypy src`, and `uv run pytest` before considering implementation complete.
- Keep external services behind interfaces with fake/local implementations for tests.
- Enforce privacy routing before embeddings, vector upserts, vector queries, or hosted LLM synthesis.

## Kokoro Usage Rules

- Load `kokoro://context/bootstrap` before drafting or planning with personal context.
- Query Kokoro before broad search for personal memory, trackers, people, companies, current status, and relationship questions.
- Use graph-first retrieval for entity, relationship, dependency, tracker, and pipeline questions.
- Respect privacy tiers: private, sensitive, gated, and archive content must not be sent to hosted services by default.
