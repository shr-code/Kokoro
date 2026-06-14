#!/usr/bin/env python
from __future__ import annotations

import argparse
import asyncio
import re
from pathlib import Path
from typing import Any

from kokoro.app import build_container
from kokoro.models import KokoroMetadata, RelationshipTriple, StoreContextRequest

FRONTMATTER_RE = re.compile(r"\A---\n(?P<body>.*?)\n---\n(?P<content>.*)\Z", re.DOTALL)
TRIPLE_RE = re.compile(r"(?P<src>[\w./ -]+)\s+-\[(?P<rel>[A-Z_ -]+)\]->\s+(?P<dst>[\w./ -]+)")


async def migrate_vault(vault_path: Path) -> int:
    container = build_container()
    auth = await container.service.auth()
    count = 0
    for note in vault_path.rglob("*.md"):
        parsed = parse_note(note)
        metadata = KokoroMetadata.model_validate(parsed["metadata"])
        metadata = metadata.model_copy(
            update={
                "source_refs": sorted(set(metadata.source_refs + [str(note)])),
                "tags": sorted(set(metadata.tags + ["source/obsidian-vault"])),
            }
        )
        await container.service.store_context(
            auth,
            StoreContextRequest(content=parsed["content"], metadata=metadata),
        )
        triples = [
            RelationshipTriple(
                source_id=_slug(match.group("src")),
                relationship=_slug(match.group("rel")).upper(),
                target_id=_slug(match.group("dst")),
                properties={"source_ref": str(note)},
            )
            for match in TRIPLE_RE.finditer(parsed["content"])
        ]
        if triples:
            await container.graph.add_relationships(auth, triples)
        count += 1
    return count


def parse_note(path: Path) -> dict[str, Any]:
    raw = path.read_text(encoding="utf-8")
    metadata: dict[str, Any] = {"id": _slug(path.stem), "type": "source"}
    content = raw
    match = FRONTMATTER_RE.match(raw)
    if match:
        metadata.update(_parse_frontmatter(match.group("body")))
        content = match.group("content").strip()
    metadata.setdefault("id", _slug(path.stem))
    metadata.setdefault("privacy", "internal")
    metadata.setdefault("memory_role", "retrievable")
    return {"metadata": metadata, "content": content}


def _parse_frontmatter(body: str) -> dict[str, Any]:
    parsed: dict[str, Any] = {}
    for line in body.splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        parsed[key.strip()] = _parse_value(value.strip())
    return parsed


def _parse_value(value: str) -> Any:
    if value.startswith("[") and value.endswith("]"):
        return [part.strip().strip("\"'") for part in value.strip("[]").split(",") if part.strip()]
    if "," in value:
        return [part.strip() for part in value.split(",") if part.strip()]
    return value.strip("\"'")


def _slug(value: str) -> str:
    return "".join(char.lower() if char.isalnum() else "-" for char in value).strip("-")


def main() -> None:
    parser = argparse.ArgumentParser(description="Import an Obsidian-style vault into Kokoro.")
    parser.add_argument("--vault-path", required=True, type=Path)
    args = parser.parse_args()
    count = asyncio.run(migrate_vault(args.vault_path))
    print(f"Imported {count} notes into Kokoro.")


if __name__ == "__main__":
    main()
