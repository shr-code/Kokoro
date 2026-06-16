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

    assert parsed["metadata"]["id"] == "shrud-acme"
    assert parsed["metadata"]["type"] == "tracker"
    assert parsed["metadata"]["privacy"] == "internal"
    assert "Company -[HAS_CONTACT]-> Jane" in parsed["content"]


def test_parse_note_maps_shrud_private_paths(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    private_dir = vault / "99_Private" / "Career_Raw"
    private_dir.mkdir(parents=True)
    note = private_dir / "Resume Source.md"
    note.write_text(
        """---
type: raw_resume
sensitivity: public
confidence: high
---
[[Resume Master]]
""",
        encoding="utf-8",
    )

    parsed = parse_note(note, vault_path=vault)

    assert parsed["metadata"]["id"] == "shrud-99-private-career-raw-resume-source"
    assert parsed["metadata"]["privacy"] == "private"
    assert parsed["metadata"]["memory_role"] == "gated"
    assert parsed["metadata"]["confidence"] == "confirmed"
    assert parsed["metadata"]["relative_path"] == "99_Private/Career_Raw/Resume Source.md"
    assert parsed["metadata"]["obsidian_links"] == ["Resume Master"]


def test_parse_note_maps_mixed_sensitivity_to_sensitive(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    career_dir = vault / "02_Career"
    career_dir.mkdir(parents=True)
    note = career_dir / "Career Dashboard.md"
    note.write_text(
        """---
type: dashboard
sensitivity: mixed
confidence: medium
---
Dashboard
""",
        encoding="utf-8",
    )

    parsed = parse_note(note, vault_path=vault)

    assert parsed["metadata"]["privacy"] == "sensitive"
    assert parsed["metadata"]["memory_role"] == "gated"
    assert parsed["metadata"]["confidence"] == "inferred"
