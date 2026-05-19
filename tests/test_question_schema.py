"""Unit tests for question schema, loading, and validation."""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from src.questions.loader import load_questions
from src.questions.schema import Category, ExpectedBehavior, Question
from src.questions.validate import validate_questions


def _answerable_payload(question_id: str = "Q-1-001") -> dict:
    return {
        "id": question_id,
        "category": "1_grounded_direct",
        "text": "What was the reported figure?",
        "gold_answer": "The figure was 42.",
        "gold_source_ids": ["Reliance-FY24-deadbeef"],
        "gold_citation_quotes": ["figure was 42"],
        "expected_behavior": "answer",
        "company": "Reliance",
        "fiscal_year": "FY24",
        "difficulty": "easy",
        "version": 1,
    }


def test_out_of_domain_requires_empty_gold_fields() -> None:
    with pytest.raises(ValidationError, match="gold_source_ids"):
        Question.model_validate(
            {
                "id": "Q-4-001",
                "category": "4_out_of_domain",
                "text": "What is not in the corpus?",
                "gold_answer": None,
                "gold_source_ids": ["chunk-1"],
                "expected_behavior": "abstain",
            }
        )

    question = Question.model_validate(
        {
            "id": "Q-4-001",
            "category": "4_out_of_domain",
            "text": "What is not in the corpus?",
            "gold_answer": None,
            "gold_source_ids": [],
            "expected_behavior": "abstain",
        }
    )
    assert question.expected_behavior == ExpectedBehavior.ABSTAIN


def test_answerable_questions_require_source_and_answer() -> None:
    payload = _answerable_payload()
    payload["gold_source_ids"] = []
    with pytest.raises(ValidationError, match="gold_source_id"):
        Question.model_validate(payload)

    payload = _answerable_payload()
    payload["gold_answer"] = None
    with pytest.raises(ValidationError, match="gold_answer"):
        Question.model_validate(payload)


def test_question_id_must_start_with_q() -> None:
    payload = _answerable_payload("bad-id")
    with pytest.raises(ValidationError, match="Question id"):
        Question.model_validate(payload)


def test_load_questions_validates_jsonl(tmp_path) -> None:
    questions_path = tmp_path / "questions.jsonl"
    questions_path.write_text(json.dumps(_answerable_payload()) + "\n\n", encoding="utf-8")

    questions = load_questions(questions_path)

    assert len(questions) == 1
    assert questions[0].category == Category.GROUNDED_DIRECT


def test_load_questions_reports_line_number_for_bad_json(tmp_path) -> None:
    questions_path = tmp_path / "questions.jsonl"
    questions_path.write_text(
        json.dumps(_answerable_payload()) + "\nnot-json\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="questions.jsonl:2"):
        load_questions(questions_path)


def test_validate_questions_checks_duplicates_and_category_counts(tmp_path, monkeypatch) -> None:
    questions_path = tmp_path / "questions.jsonl"
    questions_path.write_text(
        "\n".join(
            [
                json.dumps(_answerable_payload("Q-1-001")),
                json.dumps(_answerable_payload("Q-1-001")),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "src.questions.validate.EXPECTED_CATEGORY_COUNTS",
        {Category.GROUNDED_DIRECT: 1},
    )

    errors = validate_questions(questions_path)

    assert any("duplicate question id" in error for error in errors)
    assert any("has 2 questions; expected 1" in error for error in errors)


def test_validate_questions_accepts_minimal_clean_file(tmp_path, monkeypatch) -> None:
    questions_path = tmp_path / "questions.jsonl"
    questions_path.write_text(json.dumps(_answerable_payload()) + "\n", encoding="utf-8")
    monkeypatch.setattr(
        "src.questions.validate.EXPECTED_CATEGORY_COUNTS",
        {Category.GROUNDED_DIRECT: 1},
    )

    assert validate_questions(questions_path) == []


def test_validate_questions_checks_fallback_quote_support(tmp_path, monkeypatch) -> None:
    questions_path = tmp_path / "questions.jsonl"
    payload = _answerable_payload()
    payload["gold_source_ids"] = ["chunk-1"]
    payload["gold_citation_quotes"] = ["figure was 42"]
    questions_path.write_text(json.dumps(payload) + "\n", encoding="utf-8")
    vectorstore_path = tmp_path / "vectors"
    vectorstore_path.mkdir()
    (vectorstore_path / "annual_reports.json").write_text(
        json.dumps(
            [
                {
                    "id": "chunk-1",
                    "document": "The reported figure was 42 in the annual report.",
                    "metadata": {},
                    "embedding": [1.0],
                }
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "src.questions.validate.EXPECTED_CATEGORY_COUNTS",
        {Category.GROUNDED_DIRECT: 1},
    )

    assert validate_questions(questions_path, chroma_path=vectorstore_path) == []

    payload["gold_citation_quotes"] = ["not in the supporting chunk"]
    questions_path.write_text(json.dumps(payload) + "\n", encoding="utf-8")

    errors = validate_questions(questions_path, chroma_path=vectorstore_path)

    assert any("gold_citation_quote not found" in error for error in errors)
