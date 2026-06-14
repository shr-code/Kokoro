from __future__ import annotations

from pathlib import Path

from scripts.migrate_vault import parse_note


def test_parse_note_frontmatter_and_relationships_fixture(tmp_path: Path) -> None:
    note = tmp_path / "Acme.md"
    note.write_text(
        """---
type: tracker
privacy: internal
memory_role: retrievable
tags: [domain/job-search, type/tracker]
---
Company -[HAS_CONTACT]-> Jane
""",
        encoding="utf-8",
    )

    parsed = parse_note(note)

    assert parsed["metadata"]["id"] == "acme"
    assert parsed["metadata"]["type"] == "tracker"
    assert parsed["metadata"]["privacy"] == "internal"
    assert "Company -[HAS_CONTACT]-> Jane" in parsed["content"]
