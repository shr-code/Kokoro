#!/usr/bin/env python
from __future__ import annotations

import argparse
import asyncio
import hashlib
import re
from pathlib import Path
from typing import Any

from kokoro.app import build_container
from kokoro.models import KokoroMetadata, RelationshipTriple, StoreContextRequest

FRONTMATTER_RE = re.compile(r"\A---\n(?P<body>.*?)\n---\n(?P<content>.*)\Z", re.DOTALL)
TRIPLE_RE = re.compile(r"(?P<src>[\w./ -]+)\s+-\[(?P<rel>[A-Z_ -]+)\]->\s+(?P<dst>[\w./ -]+)")
WIKILINK_RE = re.compile(r"\[\[(?P<target>[^\]|#]+)(?:#[^\]|]+)?(?:\|[^\]]+)?\]\]")
PRIVATE_PATH_PREFIXES = (
    "99_Private/",
    "04_Health_Fitness/",
)
SENSITIVE_PATH_PREFIXES = (
    "00_Inbox/",
    "01_Daily/",
    "05_Travel/",
    "06_Personal_Ops/",
    "02_Career/Resume/",
)
SENSITIVE_EXACT_PATHS = {
    "02_Career/Profiles/Naukri Profile.md",
    "98_System/Source Map.md",
    "98_System/Templates/Email Update Template.md",
}
ALWAYS_ON_TYPES = {
    "dashboard",
    "index",
    "protocol",
    "schema",
    "source_map",
    "style_guide",
}
CONFIDENCE_MAP = {
    "high": "confirmed",
    "medium": "inferred",
    "low": "unresolved",
}
STATUS_MAP = {
    "active": "active",
    "stable": "stable",
    "archived": "archived",
    "replaced": "archived",
    "sample": "archived",
}


async def migrate_vault(
    vault_path: Path,
    *,
    dry_run: bool = False,
    extra_notes: list[Path] | None = None,
) -> int:
    container = None if dry_run else build_container()
    auth = None if container is None else await container.service.auth()
    count = 0
    notes = [*vault_path.rglob("*.md"), *(extra_notes or [])]
    for note in notes:
        parsed = parse_note(
            note, vault_path=vault_path if _is_relative_to(note, vault_path) else None
        )
        metadata = KokoroMetadata.model_validate(parsed["metadata"])
        metadata = metadata.model_copy(
            update={
                "source_refs": sorted(set(metadata.source_refs + [str(note)])),
                "tags": sorted(set(metadata.tags + ["source/obsidian-vault"])),
            }
        )
        if container is not None and auth is not None:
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
        triples.extend(
            RelationshipTriple(
                source_id=str(metadata.id),
                relationship="LINKS_TO",
                target_id=f"shrud-{_slug(target)}",
                properties={"source_ref": str(note), "link_type": "obsidian_wikilink"},
            )
            for target in parsed["metadata"].get("obsidian_links", [])
        )
        if triples and container is not None and auth is not None:
            await container.graph.add_relationships(auth, triples)
        count += 1
    return count


def parse_note(path: Path, vault_path: Path | None = None) -> dict[str, Any]:
    raw = path.read_text(encoding="utf-8")
    relative_path = _relative_path(path, vault_path)
    metadata: dict[str, Any] = {
        "id": _note_id(relative_path),
        "type": "source",
        "source_path": str(path),
        "relative_path": relative_path,
        "content_sha256": hashlib.sha256(raw.encode("utf-8")).hexdigest(),
        "obsidian_links": sorted(set(WIKILINK_RE.findall(raw))),
        "tags": ["source/obsidian-vault", "vault/shrud", f"domain/{_domain_tag(relative_path)}"],
        "source_refs": [str(path)],
    }
    if vault_path is not None:
        metadata["vault_root"] = str(vault_path)
    content = raw
    match = FRONTMATTER_RE.match(raw)
    if match:
        frontmatter = _parse_frontmatter(match.group("body"))
        metadata.update(frontmatter)
        metadata["original_sensitivity"] = frontmatter.get("sensitivity")
        metadata["original_status"] = frontmatter.get("status")
        content = match.group("content").strip()
    metadata["id"] = _note_id(relative_path)
    metadata["category"] = metadata.get("domain") or _domain_tag(relative_path)
    metadata["status"] = _normalize_status(str(metadata.get("status", "active")))
    metadata["confidence"] = _normalize_confidence(str(metadata.get("confidence", "medium")))
    metadata["privacy"] = _privacy_for_note(relative_path, metadata)
    metadata["memory_role"] = _memory_role_for_note(relative_path, metadata)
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


def _relative_path(path: Path, vault_path: Path | None) -> str:
    if vault_path is None:
        return path.name
    return path.relative_to(vault_path).as_posix()


def _is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def _note_id(relative_path: str) -> str:
    path_without_suffix = str(Path(relative_path).with_suffix(""))
    return f"shrud-{_slug(path_without_suffix)}"


def _domain_tag(relative_path: str) -> str:
    top_level = relative_path.split("/", 1)[0]
    return _slug(top_level.removeprefix("00_").removeprefix("01_").removeprefix("02_"))


def _privacy_for_note(relative_path: str, metadata: dict[str, Any]) -> str:
    if relative_path.startswith(PRIVATE_PATH_PREFIXES):
        return "private"
    if relative_path.startswith(SENSITIVE_PATH_PREFIXES) or relative_path in SENSITIVE_EXACT_PATHS:
        return "sensitive"
    sensitivity = str(metadata.get("sensitivity") or metadata.get("privacy") or "").lower()
    if sensitivity == "private":
        return "private"
    if sensitivity == "mixed":
        return "sensitive"
    if sensitivity == "public":
        return "public"
    if sensitivity in {"internal", "sensitive"}:
        return sensitivity
    return "internal"


def _memory_role_for_note(relative_path: str, metadata: dict[str, Any]) -> str:
    if metadata["privacy"] in {"private", "sensitive"}:
        return "gated"
    note_type = str(metadata.get("type", "source"))
    if note_type in ALWAYS_ON_TYPES and "Sample" not in Path(relative_path).name:
        return "always_on"
    if "Replace Me" in Path(relative_path).name:
        return "archive"
    return "retrievable"


def _normalize_confidence(value: str) -> str:
    normalized = value.lower().strip()
    return CONFIDENCE_MAP.get(normalized, normalized)


def _normalize_status(value: str) -> str:
    normalized = value.lower().strip()
    return STATUS_MAP.get(normalized, "active")


def _slug(value: str) -> str:
    return "".join(char.lower() if char.isalnum() else "-" for char in value).strip("-")


def main() -> None:
    parser = argparse.ArgumentParser(description="Import an Obsidian-style vault into Kokoro.")
    parser.add_argument("--vault-path", required=True, type=Path)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Parse and count notes without writing.",
    )
    parser.add_argument(
        "--extra-note",
        action="append",
        default=[],
        type=Path,
        help="Additional markdown file to import outside the vault root.",
    )
    args = parser.parse_args()
    count = asyncio.run(
        migrate_vault(args.vault_path, dry_run=args.dry_run, extra_notes=args.extra_note)
    )
    action = "Parsed" if args.dry_run else "Imported"
    print(f"{action} {count} notes into Kokoro.")


if __name__ == "__main__":
    main()
