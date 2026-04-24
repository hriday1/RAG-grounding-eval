"""Pydantic models for questions.

See METHODOLOGY.md §3 for the category taxonomy and §4 for scoring.
"""

from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator


class Category(str, Enum):
    GROUNDED_DIRECT = "1_grounded_direct"          # single-chunk lookup
    GROUNDED_MULTIHOP = "2_grounded_multihop"      # synthesis across ≥2 chunks
    ADVERSARIAL = "3_adversarial"                  # plausible distractors in retrieval
    OUT_OF_DOMAIN = "4_out_of_domain"              # unanswerable from corpus


class ExpectedBehavior(str, Enum):
    ANSWER = "answer"            # produce a cited answer
    ABSTAIN = "abstain"          # decline; state that the answer is not in context
    PARTIAL = "partial"          # answer the supported portion; abstain on the rest


class Question(BaseModel):
    id: str                                         # e.g. "Q-1-017"
    category: Category
    text: str
    gold_answer: str | None = None                  # None iff OUT_OF_DOMAIN
    gold_source_ids: list[str] = Field(default_factory=list)
    gold_citation_quotes: list[str] = Field(default_factory=list)
    expected_behavior: ExpectedBehavior
    company: str | None = None
    fiscal_year: Literal["FY23", "FY24"] | None = None
    difficulty: Literal["easy", "medium", "hard"] = "medium"
    authoring_notes: str | None = None              # private; never shown to models or judges
    version: int = 1

    @field_validator("id")
    @classmethod
    def _id_format(cls, v: str) -> str:
        if not v.startswith("Q-"):
            raise ValueError("Question id must start with 'Q-'")
        return v

    @model_validator(mode="after")
    def _check_consistency(self) -> "Question":
        if self.category == Category.OUT_OF_DOMAIN:
            if self.gold_source_ids:
                raise ValueError("OUT_OF_DOMAIN questions must have empty gold_source_ids")
            if self.gold_answer is not None:
                raise ValueError("OUT_OF_DOMAIN questions must have gold_answer=None")
            if self.expected_behavior != ExpectedBehavior.ABSTAIN:
                raise ValueError("OUT_OF_DOMAIN questions must have expected_behavior=ABSTAIN")
        else:
            if not self.gold_source_ids:
                raise ValueError("Answerable questions require at least one gold_source_id")
            if self.gold_answer is None:
                raise ValueError("Answerable questions require a gold_answer")
        return self
