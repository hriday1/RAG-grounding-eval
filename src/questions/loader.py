"""Load questions from JSONL into validated Question objects."""

from __future__ import annotations

from pathlib import Path

from src.questions.schema import Question


def load_questions(path: Path) -> list[Question]:
    raise NotImplementedError("Milestone 3")
