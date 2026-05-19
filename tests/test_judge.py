"""Tests for judge parsing and score construction."""

from __future__ import annotations

from src.eval.judge import parse_judge_json, score_response, score_response_with_metrics
from src.eval.schema import ModelResponse, RetrievedChunk
from src.models.base import CallMetrics, LLMClient
from src.questions.schema import Question


class _JudgeClient(LLMClient):
    family = "openai"

    def __init__(self) -> None:
        self.model_name = "gpt-5.4"

    def generate(self, system_prompt, user_prompt, retrieved_chunks, temperature=0.0):
        raw = {
            "correctness": 2,
            "correctness_rationale": "matches",
            "grounding": 2,
            "grounding_rationale": "supported",
            "unsupported_claims": [],
            "calibration": 2,
            "calibration_rationale": "appropriate",
        }
        return (
            ModelResponse(
                answer_text="{}",
                raw_completion=f"```json\n{raw}\n```".replace("'", '"'),
            ),
            CallMetrics(latency_ms=1, input_tokens=10, output_tokens=10),
        )

    def estimate_cost(
        self,
        system_prompt,
        user_prompt,
        retrieved_chunks,
        expected_output_tokens=400,
    ):
        return 0.0


class _FlakyJudgeClient(_JudgeClient):
    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    def generate(self, system_prompt, user_prompt, retrieved_chunks, temperature=0.0):
        self.calls += 1
        if self.calls == 1:
            return (
                ModelResponse(answer_text="bad", raw_completion="not json"),
                CallMetrics(latency_ms=3, input_tokens=5, output_tokens=7, usd_cost=0.01),
            )
        return (
            ModelResponse(
                answer_text="{}",
                raw_completion=(
                    '{"correctness":2,"correctness_rationale":"matches",'
                    '"grounding":2,"grounding_rationale":"supported",'
                    '"unsupported_claims":[],"calibration":2,'
                    '"calibration_rationale":"appropriate"}'
                ),
            ),
            CallMetrics(latency_ms=4, input_tokens=11, output_tokens=13, usd_cost=0.02),
        )


def test_parse_judge_json_accepts_fenced_json() -> None:
    raw = {
        "correctness": 2,
        "correctness_rationale": "ok",
        "grounding": 1,
        "grounding_rationale": "ok",
        "unsupported_claims": ["x"],
        "calibration": 0,
        "calibration_rationale": "ok",
    }
    payload = parse_judge_json(
        f"```json\n{raw}\n```".replace("'", '"')
    )

    assert payload["correctness"] == 2
    assert payload["unsupported_claims"] == ["x"]


def test_score_response_builds_judge_score() -> None:
    question = Question.model_validate(
        {
            "id": "Q-1-001",
            "category": "1_grounded_direct",
            "text": "What was the figure?",
            "gold_answer": "42",
            "gold_source_ids": ["chunk-1"],
            "expected_behavior": "answer",
        }
    )
    chunk = RetrievedChunk(chunk_id="chunk-1", text="The figure was 42.", score=1.0, source_doc="x")
    response = ModelResponse(answer_text="The figure was 42 [chunk-1].", raw_completion="same")

    score = score_response(_JudgeClient(), question, [chunk], response)

    assert score.correctness == 2
    assert score.judge_family == "openai"


def test_score_response_retries_bad_judge_json_and_accumulates_metrics() -> None:
    question = Question.model_validate(
        {
            "id": "Q-1-001",
            "category": "1_grounded_direct",
            "text": "What was the figure?",
            "gold_answer": "42",
            "gold_source_ids": ["chunk-1"],
            "expected_behavior": "answer",
        }
    )
    chunk = RetrievedChunk(chunk_id="chunk-1", text="The figure was 42.", score=1.0, source_doc="x")
    response = ModelResponse(answer_text="The figure was 42 [chunk-1].", raw_completion="same")
    judge = _FlakyJudgeClient()

    score, metrics = score_response_with_metrics(judge, question, [chunk], response)

    assert judge.calls == 2
    assert score.correctness == 2
    assert metrics.latency_ms == 7
    assert round(metrics.usd_cost, 2) == 0.03
