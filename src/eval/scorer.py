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
    raise NotImplementedError("Milestone 5")


def is_contested(judges: list[JudgeScore]) -> bool:
    """True iff any dimension has judge disagreement > 1 score-point."""
    raise NotImplementedError("Milestone 5")


def grounding_fidelity_score(
    mean_scores: dict[str, float],
    weights: dict[str, float] = WEIGHTS_PRIMARY,
) -> float:
    """Compute GFS in [0, 1] from mean dimension scores in [0, 2]."""
    raise NotImplementedError("Milestone 5")
