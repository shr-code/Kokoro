from __future__ import annotations

import argparse
import asyncio
import json
from typing import Any

from kokoro.app import build_container
from kokoro.models import Confidence, MemoryRole, Privacy, RetrievalFilters


def main() -> None:
    parser = argparse.ArgumentParser(description="Re-index Kokoro memories into vector backends")
    parser.add_argument("--query", default=None, help="Optional text filter before re-indexing")
    parser.add_argument("--type", default=None, help="Filter by metadata.type")
    parser.add_argument("--category", default=None, help="Filter by metadata.category")
    parser.add_argument("--privacy", choices=[item.value for item in Privacy], default=None)
    parser.add_argument("--confidence", choices=[item.value for item in Confidence], default=None)
    parser.add_argument("--memory-role", choices=[item.value for item in MemoryRole], default=None)
    parser.add_argument("--include-private", action="store_true")
    parser.add_argument("--include-archived", action="store_true")
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument(
        "--confirm-hosted-private",
        action="store_true",
        help="Required when private/sensitive records route to hosted vectors",
    )
    parser.add_argument("--write", action="store_true", help="Perform writes; default is dry-run")
    args = parser.parse_args()
    asyncio.run(_run(args))


async def _run(args: argparse.Namespace) -> None:
    container = build_container()
    auth = await container.service.auth()
    filters = RetrievalFilters(
        type=args.type,
        category=args.category,
        privacy=args.privacy,
        confidence=args.confidence,
        memory_role=args.memory_role,
        include_private=args.include_private,
        include_archived=args.include_archived,
        limit=args.limit,
        offset=args.offset,
    )
    result = await container.service.reindex_vectors(
        auth,
        query=args.query,
        filters=filters,
        dry_run=not args.write,
        confirm_hosted_private=args.confirm_hosted_private,
    )
    print(json.dumps(result.model_dump(mode="json"), indent=2))
    await _close_graph(container.graph)


async def _close_graph(graph: Any) -> None:
    close = getattr(graph, "close", None)
    if close is not None:
        await close()


if __name__ == "__main__":
    main()
