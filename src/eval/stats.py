"""Statistical analysis: bootstrap CIs, McNemar's test, Cohen's kappa.

See METHODOLOGY.md §8.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BootstrapCI:
    point: float
    lo: float                                # 2.5th percentile (BCa)
    hi: float                                # 97.5th percentile (BCa)
    n_resamples: int = 10_000


def bootstrap_ci(values: list[float], n_resamples: int = 10_000) -> BootstrapCI:
    """BCa bootstrap 95% CI."""
    raise NotImplementedError("Milestone 6")


def mcnemar_pair(
    correct_a: list[bool],
    correct_b: list[bool],
) -> dict[str, float]:
    """McNemar's test on binarized correctness between two models."""
    raise NotImplementedError("Milestone 6")


def cohens_kappa(labels_a: list[int], labels_b: list[int]) -> float:
    """Cohen's kappa — inter-rater agreement."""
    raise NotImplementedError("Milestone 5")
