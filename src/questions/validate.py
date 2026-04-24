"""Sanity checks on the question set.

Verifies schema integrity and referential integrity against the built Chroma
index:
- every gold_source_id in an answerable question resolves to a real chunk;
- OUT_OF_DOMAIN questions have empty gold_source_ids;
- id uniqueness;
- category counts match the pre-registered allocation
  (45 / 45 / 65 / 45 — see METHODOLOGY.md §3).
"""

from __future__ import annotations

from pathlib import Path


def validate_questions(
    questions_path: Path,
    chroma_path: Path | None = None,
) -> list[str]:
    """Return a list of validation errors; empty list means clean."""
    raise NotImplementedError("Milestone 3")
