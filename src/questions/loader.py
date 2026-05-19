"""Load questions from JSONL into validated Question objects."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import ValidationError

from src.questions.schema import Question


def load_questions(path: Path) -> list[Question]:
    """Load a JSONL question file and validate every row.

    Blank lines are ignored. Parse and schema errors include the line number so
    an authoring run can jump straight to the bad record.
    """
    questions: list[Question] = []
    with path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue

            try:
                payload = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"{path}:{line_number}: invalid JSON: {exc.msg}"
                ) from exc

            try:
                questions.append(Question.model_validate(payload))
            except ValidationError as exc:
                raise ValueError(
                    f"{path}:{line_number}: invalid question: {exc}"
                ) from exc

    return questions
