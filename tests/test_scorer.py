"""Unit tests for scoring logic."""

from __future__ import annotations

import pytest

from src.eval.judge import judges_for_subject
from src.eval.schema import JudgeScore
from src.eval.scorer import (
    WEIGHTS_EQUAL,
    aggregate_judges,
    grounding_fidelity_score,
    is_contested,
)


def _judge(
    correctness: int,
    grounding: int,
    calibration: int,
    family: str = "openai",
    model: str = "gpt-5.4",
) -> JudgeScore:
    return JudgeScore(
        correctness=correctness,
        grounding=grounding,
        calibration=calibration,
        correctness_rationale="gold and answer match",
        grounding_rationale="chunk supports answer",
        calibration_rationale="confidence is appropriate",
        unsupported_claims=[],
        judge_model=model,
        judge_family=family,
        judge_run_id="judge-run-1",
    )


class _Client:
    def __init__(self, family: str, model_name: str) -> None:
        self.family = family
        self.model_name = model_name


def test_aggregate_judges_means_each_dimension() -> None:
    scores = aggregate_judges([_judge(2, 1, 2), _judge(1, 2, 0)])

    assert scores == {"correctness": 1.5, "grounding": 1.5, "calibration": 1.0}


def test_is_contested_when_any_dimension_differs_by_more_than_one() -> None:
    assert is_contested([_judge(2, 2, 2), _judge(0, 2, 2)])
    assert not is_contested([_judge(2, 2, 2), _judge(1, 2, 1)])


def test_grounding_fidelity_score_primary_and_equal_weights() -> None:
    mean_scores = {"grounding": 2.0, "correctness": 1.0, "calibration": 1.0}

    assert grounding_fidelity_score(mean_scores) == pytest.approx(0.70)
    assert grounding_fidelity_score(mean_scores, WEIGHTS_EQUAL) == pytest.approx(2 / 3)


def test_grounding_fidelity_score_validates_dimensions() -> None:
    with pytest.raises(ValueError, match="missing"):
        grounding_fidelity_score({"grounding": 1.0, "correctness": 1.0})

    with pytest.raises(ValueError, match=r"\[0, 2\]"):
        grounding_fidelity_score({"grounding": 3.0, "correctness": 1.0, "calibration": 1.0})


def test_judges_for_subject_never_returns_same_family() -> None:
    available = [
        _Client("anthropic", "claude-sonnet-4-6"),
        _Client("openai", "gpt-5.4"),
        _Client("google", "gemini-3.1-pro"),
    ]

    judges = judges_for_subject("openai", available)  # type: ignore[arg-type]

    assert [judge.family for judge in judges] == ["anthropic", "google"]


def test_judges_for_subject_requires_two_cross_family_judges() -> None:
    available = [_Client("openai", "gpt-5.4"), _Client("google", "gemini-3.1-pro")]

    with pytest.raises(ValueError, match="Need"):
        judges_for_subject("openai", available)  # type: ignore[arg-type]
