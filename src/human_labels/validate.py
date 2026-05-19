"""Validation and agreement summaries for human-label JSONL files."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

from src.eval.schema import EvalResult
from src.eval.stats import cohens_kappa
from src.human_labels.loader import load_human_labels
from src.human_labels.schema import HumanLabel

SCORE_DIMENSIONS = ("correctness", "grounding", "calibration")


@dataclass(frozen=True)
class AgreementRow:
    annotator_pair: str
    dimension: str
    n: int
    kappa: float


def validate_human_labels(
    labels_path: Path,
    results_dir: Path | None = None,
    expected_annotators_per_item: int | None = 2,
) -> list[str]:
    """Return validation errors for a human-label JSONL file."""
    if not labels_path.exists():
        return [f"{labels_path} does not exist"]

    try:
        labels = load_human_labels(labels_path)
    except ValueError as exc:
        return [str(exc)]
    if not labels:
        return [f"{labels_path} contains no human labels"]

    errors: list[str] = []
    _extend_duplicate_errors(labels, errors)
    _extend_coverage_errors(labels, expected_annotators_per_item, errors)
    if results_dir is not None:
        _extend_result_reference_errors(labels, results_dir, errors)
    return errors


def compute_pairwise_agreement(labels: list[HumanLabel]) -> list[AgreementRow]:
    """Compute Cohen's kappa for every annotator pair and score dimension."""
    by_item: dict[tuple[str, str, str, int], dict[str, HumanLabel]] = defaultdict(dict)
    for label in labels:
        if label.annotator_id in by_item[label.item_key]:
            raise ValueError(
                "duplicate annotator label for "
                f"{label.item_key} by {label.annotator_id}"
            )
        by_item[label.item_key][label.annotator_id] = label

    paired_scores: dict[tuple[str, str, str], tuple[list[int], list[int]]] = {}
    for annotator_labels in by_item.values():
        annotator_ids = sorted(annotator_labels)
        for left_id, right_id in combinations(annotator_ids, 2):
            left = annotator_labels[left_id]
            right = annotator_labels[right_id]
            for dimension in SCORE_DIMENSIONS:
                key = (left_id, right_id, dimension)
                if key not in paired_scores:
                    paired_scores[key] = ([], [])
                paired_scores[key][0].append(getattr(left, dimension))
                paired_scores[key][1].append(getattr(right, dimension))

    rows: list[AgreementRow] = []
    for (left_id, right_id, dimension), (left_scores, right_scores) in sorted(
        paired_scores.items()
    ):
        rows.append(
            AgreementRow(
                annotator_pair=f"{left_id} / {right_id}",
                dimension=dimension,
                n=len(left_scores),
                kappa=cohens_kappa(left_scores, right_scores),
            )
        )
    return rows


def agreement_report_markdown(rows: list[AgreementRow]) -> str:
    """Render pairwise human-label agreement rows as Markdown."""
    lines = [
        "# Human Label Agreement",
        "",
        "| Annotator Pair | Dimension | N | Cohen's kappa |",
        "|---|---|---:|---:|",
    ]
    if not rows:
        lines.append("| _Need at least two labels on one response_ | - | 0 | - |")
    else:
        for row in rows:
            lines.append(
                f"| {row.annotator_pair} | {row.dimension} | {row.n} | "
                f"{row.kappa:.3f} |"
            )
    return "\n".join(lines) + "\n"


def _extend_duplicate_errors(labels: list[HumanLabel], errors: list[str]) -> None:
    id_counts = Counter(label.id for label in labels)
    for label_id, count in sorted(id_counts.items()):
        if count > 1:
            errors.append(f"duplicate human label id {label_id!r} appears {count} times")

    annotator_counts = Counter(label.annotator_key for label in labels)
    for key, count in sorted(annotator_counts.items()):
        if count > 1:
            run_id, question_id, subject_model, run_index, annotator_id = key
            errors.append(
                "duplicate label for "
                f"run={run_id} question={question_id} model={subject_model} "
                f"run_index={run_index} annotator={annotator_id}"
            )


def _extend_coverage_errors(
    labels: list[HumanLabel],
    expected_annotators_per_item: int | None,
    errors: list[str],
) -> None:
    if expected_annotators_per_item is None:
        return
    if expected_annotators_per_item <= 0:
        return

    annotators_by_item: dict[tuple[str, str, str, int], set[str]] = defaultdict(set)
    for label in labels:
        annotators_by_item[label.item_key].add(label.annotator_id)

    for (run_id, question_id, subject_model, run_index), annotators in sorted(
        annotators_by_item.items()
    ):
        if len(annotators) != expected_annotators_per_item:
            errors.append(
                f"{question_id}/{subject_model}/run_index={run_index} in run {run_id} "
                f"has {len(annotators)} annotator(s); expected "
                f"{expected_annotators_per_item}"
            )


def _extend_result_reference_errors(
    labels: list[HumanLabel],
    results_dir: Path,
    errors: list[str],
) -> None:
    result_keys, result_errors = _load_result_keys(results_dir)
    errors.extend(result_errors)
    if result_errors:
        return

    for label in labels:
        if label.item_key not in result_keys:
            run_id, question_id, subject_model, run_index = label.item_key
            errors.append(
                f"{label.id} references missing eval result "
                f"run={run_id} question={question_id} model={subject_model} "
                f"run_index={run_index}"
            )


def _load_result_keys(
    results_dir: Path,
) -> tuple[set[tuple[str, str, str, int]], list[str]]:
    if not results_dir.exists():
        return set(), [f"{results_dir} does not exist"]

    result_keys: set[tuple[str, str, str, int]] = set()
    errors: list[str] = []
    for path in sorted(results_dir.glob("*.jsonl")):
        if path.name.startswith("."):
            continue
        with path.open("r", encoding="utf-8") as f:
            for line_number, line in enumerate(f, start=1):
                if not line.strip():
                    continue
                try:
                    result = EvalResult.model_validate_json(line)
                except Exception as exc:
                    try:
                        payload = json.loads(line)
                    except json.JSONDecodeError:
                        payload = {}
                    if payload.get("error"):
                        continue
                    errors.append(f"{path}:{line_number}: invalid EvalResult: {exc}")
                    continue
                if result.error:
                    continue
                result_keys.add(
                    (
                        result.run_id,
                        result.question_id,
                        result.subject_model,
                        result.run_index,
                    )
                )

    if not result_keys and not errors:
        errors.append(f"{results_dir} contains no non-error EvalResult JSONL rows")
    return result_keys, errors
