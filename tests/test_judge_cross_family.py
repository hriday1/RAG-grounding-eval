"""Test that a model's response is never judged by its own family (METHODOLOGY §5.1)."""

from __future__ import annotations

from src.eval.judge import judges_for_subject


class _Client:
    def __init__(self, family: str) -> None:
        self.family = family
        self.model_name = family


def test_cross_family_judge_selection_excludes_subject_family() -> None:
    available = [_Client("anthropic"), _Client("openai"), _Client("google")]

    judges = judges_for_subject("anthropic", available)  # type: ignore[arg-type]

    assert {judge.family for judge in judges} == {"openai", "google"}
