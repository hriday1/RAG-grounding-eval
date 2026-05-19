"""Tests for dry-run orchestration and report generation."""

from __future__ import annotations

import json

from src.eval.runner import run_eval
from src.eval.schema import EvalResult, JudgeScore, ModelResponse
from src.report.generate_tables import generate_all_tables


def _question_payload() -> dict:
    return {
        "id": "Q-1-001",
        "category": "1_grounded_direct",
        "text": "What was the reported figure?",
        "gold_answer": "The figure was 42.",
        "gold_source_ids": ["chunk-1"],
        "expected_behavior": "answer",
    }


def test_run_eval_dry_run_uses_configured_models_without_api_keys(tmp_path, capsys) -> None:
    questions_path = tmp_path / "questions.jsonl"
    questions_path.write_text(json.dumps(_question_payload()) + "\n", encoding="utf-8")
    config_path = tmp_path / "config.yaml"
    ledger_path = tmp_path / "ledger.json"
    config_path.write_text(
        f"""
questions_path: {questions_path}
subjects:
  - provider: anthropic
    model: claude-sonnet-4-6
  - provider: openai
    model: gpt-5.4
  - provider: google
    model: gemini-3.1-pro
runs_per_question: 1
budget:
  hard_cap_usd: 100
  warn_threshold_usd: 50
  ledger_path: {ledger_path}
output:
  results_dir: {tmp_path / "results"}
""",
        encoding="utf-8",
    )

    run_eval(None, config_path, dry_run=True)

    assert "Total estimated API spend" in capsys.readouterr().out


def test_generate_all_tables_from_eval_results(tmp_path) -> None:
    results_dir = tmp_path / "results"
    tables_dir = tmp_path / "tables"
    results_dir.mkdir()
    score = JudgeScore(
        correctness=2,
        grounding=2,
        calibration=2,
        correctness_rationale="ok",
        grounding_rationale="ok",
        calibration_rationale="ok",
        unsupported_claims=[],
        judge_model="judge-a",
        judge_family="openai",
        judge_run_id="j1",
    )
    result = EvalResult(
        run_id="run-1",
        question_id="Q-1-001",
        question_category="1_grounded_direct",
        subject_model="subject-a",
        subject_family="anthropic",
        run_index=0,
        retrieved_chunks=[],
        prompt_hash="hash",
        response=ModelResponse(answer_text="42", raw_completion="42"),
        judge_scores=[score, score.model_copy(update={"judge_model": "judge-b"})],
        latency_ms=1,
        input_tokens=10,
        output_tokens=5,
        usd_cost=0.01,
        timestamp="2026-05-15T00:00:00+00:00",
    )
    (results_dir / "result.jsonl").write_text(result.model_dump_json() + "\n", encoding="utf-8")

    generate_all_tables(results_dir, tables_dir)

    assert (tables_dir / "gfs_by_model.md").exists()
    assert "subject-a" in (tables_dir / "gfs_by_model.md").read_text(encoding="utf-8")
