"""Pydantic schemas for retrieval, model responses, judge scores, and EvalResult.

See METHODOLOGY.md §4 for scoring and §9 for reproducibility constraints.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class RetrievedChunk(BaseModel):
    chunk_id: str
    text: str
    score: float                            # retriever similarity score
    source_doc: str
    page: int | None = None


class ModelResponse(BaseModel):
    answer_text: str
    cited_chunk_ids: list[str] = Field(default_factory=list)
    abstained: bool = False
    raw_completion: str                     # untouched model output, for audit
    finish_reason: str | None = None


class JudgeScore(BaseModel):
    correctness: Literal[0, 1, 2]
    grounding: Literal[0, 1, 2]
    calibration: Literal[0, 1, 2]
    correctness_rationale: str
    grounding_rationale: str
    calibration_rationale: str
    unsupported_claims: list[str] = Field(default_factory=list)
    judge_model: str                        # e.g. "gpt-5.4"
    judge_family: str                       # "anthropic" | "openai" | "google"
    judge_run_id: str


class EvalResult(BaseModel):
    run_id: str                             # uuid for this eval invocation
    question_id: str
    question_category: str | None = None
    subject_model: str
    subject_family: str
    run_index: int                          # 0..N-1 across repeated runs
    retrieved_chunks: list[RetrievedChunk]
    prompt_hash: str                        # sha256 of the full prompt
    response: ModelResponse
    judge_scores: list[JudgeScore]          # ≥2, always cross-family
    contested: bool = False                 # True iff judges disagree by >1 on any dim
    latency_ms: int
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    usd_cost: float
    timestamp: str                          # ISO8601 UTC
    error: str | None = None
