"""Load human labels from JSONL into validated objects."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import ValidationError

from src.human_labels.schema import HumanLabel


def load_human_labels(path: Path) -> list[HumanLabel]:
    """Load and schema-validate a human-label JSONL file."""
    labels: list[HumanLabel] = []
    with path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue

            try:
                payload = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc.msg}") from exc

            try:
                labels.append(HumanLabel.model_validate(payload))
            except ValidationError as exc:
                raise ValueError(f"{path}:{line_number}: invalid human label: {exc}") from exc

    return labels

