# Kokoro Claude Code Guide

Load `kokoro://context/bootstrap` before using user-specific context. For entity, relationship, tracker, current-status, and pipeline questions, query Kokoro first and prefer graph-first retrieval. Respect privacy tiers: private, sensitive, gated, and archive content must not be externalized unless Kokoro explicitly returns a safe, redacted context pack.

Use the project `.mcp.json` for local stdio development. For hosted Cloud Run, use `clients/claude-code/.mcp.hosted.json` and provide `KOKORO_MCP_TOKEN` through your shell or Claude Code authentication flow.
