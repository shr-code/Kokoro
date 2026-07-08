from __future__ import annotations

from mcp.server.fastmcp import FastMCP

from kokoro.service import KokoroService, onboarding_questions


def register(mcp: FastMCP, service: KokoroService) -> None:
    @mcp.prompt(name="remember", description="Guided capture of a new memory item.")
    def remember(
        content: str,
        category: str = "",
        privacy: str = "internal",
        tags: str = "",
    ) -> str:
        tag_line = f" Tags: {tags}." if tags else ""
        category_line = f" Category: {category}." if category else ""
        return (
            "Store this in Kokoro with store_context. Choose the correct privacy tier "
            f"(public/internal/private/sensitive) — here the user indicated '{privacy}'. "
            f"Content: {content}.{category_line}{tag_line} "
            "Confirm the privacy tier before storing anything private or sensitive."
        )

    @mcp.prompt(name="recall", description="Answer a question from Kokoro memory.")
    def recall(query: str, mode: str = "auto") -> str:
        return (
            f"Use query_context to answer: {query}. Retrieval mode hint: {mode} "
            "(auto/semantic/graph/graphrag). Only set filters.include_private=true if the user "
            "explicitly asks about private context and holds clearance."
        )

    @mcp.prompt(
        name="onboarding-interview",
        description="Walk the user through Kokoro onboarding.",
    )
    def onboarding_interview() -> str:
        lines = [
            "Interview the user to set up their Kokoro profile, then call onboard with their "
            "answers. Ask these questions one at a time:",
        ]
        for index, question in enumerate(onboarding_questions(), start=1):
            lines.append(f"{index}. {question.title}: {question.prompt}")
        lines.append(
            "Also capture personal vocabulary (people's names, personal topics, synonyms) into "
            "the profile vocabulary so Kokoro can route and tag their memories."
        )
        return "\n".join(lines)

    @mcp.prompt(name="review-proposals", description="Review and decide on staged proposals.")
    def review_proposals() -> str:
        return (
            "List the user's pending memory proposals (search_memory with confidence filters, or "
            "the kokoro://memory/unresolved resource), summarize each with its evidence, and help "
            "the user decide accept / reject / keep-both. Apply decisions with apply_memory_update."
        )
