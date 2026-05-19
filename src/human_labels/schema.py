"""Schema for human labels used to validate judge scoring."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

LabelScore = Literal[0, 1, 2]


class HumanLabel(BaseModel):
    """One human annotation for one evaluated model response."""

    id: str
    run_id: str
    question_id: str
    subject_model: str
    run_index: int = Field(ge=0)
    annotator_id: str
    correctness: LabelScore
    grounding: LabelScore
    calibration: LabelScore
    notes: str | None = None
    unsupported_claims: list[str] = Field(default_factory=list)
    version: int = Field(default=1, ge=1)

    @field_validator("id")
    @classmethod
    def validate_id(cls, value: str) -> str:
        if not value.startswith("HL-"):
            raise ValueError("human label id must start with 'HL-'")
        return value

    @field_validator("run_id", "question_id", "subject_model", "annotator_id")
    @classmethod
    def validate_nonempty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("field must not be blank")
        return value

    @property
    def item_key(self) -> tuple[str, str, str, int]:
        """Stable response key shared with EvalResult."""
        return (self.run_id, self.question_id, self.subject_model, self.run_index)

    @property
    def annotator_key(self) -> tuple[str, str, str, int, str]:
        """Response key plus annotator, used to detect duplicate labels."""
        return (*self.item_key, self.annotator_id)

