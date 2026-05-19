"""Tests for question-set audit reports."""

from __future__ import annotations

import json

from src.questions.audit import audit_questions


def test_audit_questions_reports_counts_and_flags(tmp_path) -> None:
    questions_path = tmp_path / "questions.jsonl"
    rows = [
        {
            "id": "Q-1-001",
            "category": "1_grounded_direct",
            "text": "What does the sentence beginning abc say?",
            "gold_answer": "The reported revenue was 42.",
            "gold_source_ids": ["chunk-1"],
            "gold_citation_quotes": ["reported revenue was 42"],
            "expected_behavior": "answer",
            "company": "Reliance",
            "fiscal_year": "FY24",
            "difficulty": "easy",
            "version": 1,
        },
        {
            "id": "Q-4-001",
            "category": "4_out_of_domain",
            "text": "What was the live share price?",
            "gold_answer": None,
            "gold_source_ids": [],
            "gold_citation_quotes": [],
            "expected_behavior": "abstain",
            "company": "Reliance",
            "fiscal_year": None,
            "difficulty": "medium",
            "version": 1,
        },
    ]
    questions_path.write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n",
        encoding="utf-8",
    )
    report_path = tmp_path / "audit.md"

    report = audit_questions(questions_path, report_path)

    assert "Total questions: **2**" in report
    assert "`1_grounded_direct` | 1" in report
    assert "`Q-1-001` still uses sentence-beginning" in report
    assert report_path.read_text(encoding="utf-8") == report
