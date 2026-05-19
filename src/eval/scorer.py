"""Three-dimensional scoring and the composite Grounding Fidelity Score.

See METHODOLOGY.md §4.
"""

from __future__ import annotations

from src.eval.schema import JudgeScore

# Primary weights (METHODOLOGY.md §4.4)
WEIGHTS_PRIMARY = {"grounding": 0.40, "correctness": 0.35, "calibration": 0.25}
WEIGHTS_EQUAL = {"grounding": 1 / 3, "correctness": 1 / 3, "calibration": 1 / 3}


def aggregate_judges(judges: list[JudgeScore]) -> dict[str, float]:
    """Mean of judge scores per dimension. No auto-tiebreaker."""
    if not judges:
        raise ValueError("aggregate_judges requires at least one JudgeScore")

    return {
        "correctness": sum(j.correctness for j in judges) / len(judges),
        "grounding": sum(j.grounding for j in judges) / len(judges),
        "calibration": sum(j.calibration for j in judges) / len(judges),
    }


def is_contested(judges: list[JudgeScore]) -> bool:
    """True iff any dimension has judge disagreement > 1 score-point."""
    if len(judges) < 2:
        return False

    for dimension in ("correctness", "grounding", "calibration"):
        scores = [getattr(j, dimension) for j in judges]
        if max(scores) - min(scores) > 1:
            return True
    return False


def grounding_fidelity_score(
    mean_scores: dict[str, float],
    weights: dict[str, float] = WEIGHTS_PRIMARY,
) -> float:
    """Compute GFS in [0, 1] from mean dimension scores in [0, 2]."""
    missing = {"grounding", "correctness", "calibration"} - mean_scores.keys()
    if missing:
        raise ValueError(f"mean_scores missing required dimensions: {sorted(missing)}")

    weight_total = sum(weights.values())
    if weight_total <= 0:
        raise ValueError("weights must sum to a positive value")

    score = 0.0
    for dimension, weight in weights.items():
        if dimension not in mean_scores:
            raise ValueError(f"weight supplied for unknown dimension {dimension!r}")
        dimension_score = mean_scores[dimension]
        if not 0 <= dimension_score <= 2:
            raise ValueError(
                f"{dimension} score must be in [0, 2], got {dimension_score}"
            )
        score += weight * dimension_score

    normalized = score / (2 * weight_total)
    return max(0.0, min(1.0, normalized))
