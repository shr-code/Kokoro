# IDE Setup

## Codex

Local stdio:

```toml
[mcp_servers.kokoro]
command = "python3"
args = ["-m", "kokoro.server", "--transport", "stdio"]
env = { KOKORO_ENV = "local", KOKORO_AUTH_PROVIDER = "env" }
```

Hosted:

```toml
[mcp_servers.kokoro]
url = "https://<cloud-run-url>/mcp"
bearer_token_env_var = "KOKORO_MCP_TOKEN"
```

Codex supports stdio and Streamable HTTP MCP servers in `config.toml`.

## Cursor

Copy `clients/cursor/mcp.json` to `.cursor/mcp.json`. Copy `clients/cursor/mcp.hosted.json` and replace `<cloud-run-url>` for hosted use.

## Claude Code

Use project `.mcp.json` for local stdio. For hosted HTTP, use `clients/claude-code/.mcp.hosted.json`. Claude Code accepts `type: "http"` and authorization headers in `.mcp.json`.

## Kiro

Workspace-level config lives at `.kiro/settings/mcp.json`; user-level config lives at `~/.kiro/settings/mcp.json`. Kiro supports local `command`/`args` servers and remote `url`/`headers` servers.

## Antigravity

Use `clients/antigravity/mcp.json` or `clients/antigravity/mcp.hosted.json` as generic MCP JSON templates. Verify the current Antigravity MCP config location in the app or official docs before installation.

## Usage Rules

- Load `kokoro://context/bootstrap` first.
- Query Kokoro before broad search for user memory.
- Use graph-first retrieval for entity, relationship, tracker, and current-status questions.
- Respect privacy tiers and do not externalize private/sensitive/gated content.
