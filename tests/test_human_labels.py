"""Tests for human-label loading, validation, and agreement summaries."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.human_labels.loader import load_human_labels
from src.human_labels.validate import (
    agreement_report_markdown,
    compute_pairwise_agreement,
    validate_human_labels,
)


def test_load_human_labels_validates_schema(tmp_path: Path) -> None:
    labels_path = tmp_path / "labels.jsonl"
    labels_path.write_text(
        json.dumps(_label("HL-001", "ann-a")) + "\n",
        encoding="utf-8",
    )

    labels = load_human_labels(labels_path)

    assert labels[0].id == "HL-001"
    assert labels[0].item_key == ("run-1", "Q-1-001", "model-a", 0)


def test_load_human_labels_rejects_bad_id(tmp_path: Path) -> None:
    labels_path = tmp_path / "labels.jsonl"
    labels_path.write_text(
        json.dumps({**_label("bad-id", "ann-a"), "id": "bad-id"}) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="HL-"):
        load_human_labels(labels_path)


def test_validate_human_labels_checks_duplicates_and_coverage(tmp_path: Path) -> None:
    labels_path = tmp_path / "labels.jsonl"
    labels_path.write_text(
        "\n".join(
            [
                json.dumps(_label("HL-001", "ann-a")),
                json.dumps(_label("HL-001", "ann-a")),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    errors = validate_human_labels(labels_path, expected_annotators_per_item=2)

    assert any("duplicate human label id" in error for error in errors)
    assert any("duplicate label for" in error for error in errors)
    assert any("has 1 annotator" in error for error in errors)


def test_validate_human_labels_rejects_empty_file(tmp_path: Path) -> None:
    labels_path = tmp_path / "labels.jsonl"
    labels_path.write_text("", encoding="utf-8")

    errors = validate_human_labels(labels_path)

    assert errors == [f"{labels_path} contains no human labels"]


def test_validate_human_labels_passes_two_annotators(tmp_path: Path) -> None:
    labels_path = tmp_path / "labels.jsonl"
    labels_path.write_text(
        "\n".join(
            [
                json.dumps(_label("HL-001", "ann-a")),
                json.dumps(_label("HL-002", "ann-b")),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    assert validate_human_labels(labels_path, expected_annotators_per_item=2) == []


def test_compute_pairwise_agreement_reports_kappa(tmp_path: Path) -> None:
    labels_path = tmp_path / "labels.jsonl"
    rows = []
    for idx, (left_score, right_score) in enumerate(
        [(0, 0), (0, 1), (1, 1), (1, 1)],
        start=1,
    ):
        question_id = f"Q-1-{idx:03d}"
        rows.append(
            _label(
                f"HL-{idx:03d}a",
                "ann-a",
                question_id=question_id,
                correctness=left_score,
            )
        )
        rows.append(
            _label(
                f"HL-{idx:03d}b",
                "ann-b",
                question_id=question_id,
                correctness=right_score,
            )
        )
    labels_path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")

    agreement_rows = compute_pairwise_agreement(load_human_labels(labels_path))
    correctness = [
        row for row in agreement_rows if row.dimension == "correctness"
    ][0]
    report = agreement_report_markdown(agreement_rows)

    assert correctness.annotator_pair == "ann-a / ann-b"
    assert correctness.n == 4
    assert correctness.kappa == pytest.approx(0.5)
    assert "| ann-a / ann-b | correctness | 4 | 0.500 |" in report


def _label(
    label_id: str,
    annotator_id: str,
    *,
    question_id: str = "Q-1-001",
    correctness: int = 2,
) -> dict[str, object]:
    return {
        "id": label_id,
        "run_id": "run-1",
        "question_id": question_id,
        "subject_model": "model-a",
        "run_index": 0,
        "annotator_id": annotator_id,
        "correctness": correctness,
        "grounding": 2,
        "calibration": 1,
        "notes": None,
        "unsupported_claims": [],
        "version": 1,
    }
