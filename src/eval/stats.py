"""Statistical analysis: bootstrap CIs, McNemar's test, Cohen's kappa.

See METHODOLOGY.md §8.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import comb, isclose
from statistics import NormalDist

import numpy as np

_NORMAL = NormalDist()


@dataclass(frozen=True)
class BootstrapCI:
    point: float
    lo: float                                # 2.5th percentile (BCa)
    hi: float                                # 97.5th percentile (BCa)
    n_resamples: int = 10_000


def bootstrap_ci(values: list[float], n_resamples: int = 10_000) -> BootstrapCI:
    """BCa bootstrap 95% CI."""
    if not values:
        raise ValueError("bootstrap_ci requires at least one value")
    if n_resamples <= 0:
        raise ValueError("n_resamples must be positive")

    arr = np.asarray(values, dtype=float)
    point = float(np.mean(arr))
    if len(arr) == 1 or np.allclose(arr, arr[0]):
        return BootstrapCI(point=point, lo=point, hi=point, n_resamples=n_resamples)

    rng = np.random.default_rng(20260423)
    samples = rng.choice(arr, size=(n_resamples, len(arr)), replace=True)
    bootstrap_means = np.mean(samples, axis=1)
    bootstrap_means.sort()

    proportion_less = np.mean(bootstrap_means < point)
    proportion_less = float(
        np.clip(proportion_less, 1 / (2 * n_resamples), 1 - 1 / (2 * n_resamples))
    )
    z0 = _NORMAL.inv_cdf(proportion_less)

    jackknife_means = np.array(
        [np.mean(np.delete(arr, i)) for i in range(len(arr))],
        dtype=float,
    )
    jackknife_mean = float(np.mean(jackknife_means))
    numerator = np.sum((jackknife_mean - jackknife_means) ** 3)
    denominator = 6 * np.sum((jackknife_mean - jackknife_means) ** 2) ** 1.5
    acceleration = 0.0 if isclose(float(denominator), 0.0) else float(numerator / denominator)

    def adjusted_percentile(alpha: float) -> float:
        z_alpha = _NORMAL.inv_cdf(alpha)
        denominator = 1 - acceleration * (z0 + z_alpha)
        if isclose(float(denominator), 0.0):
            return alpha
        adjusted = _NORMAL.cdf(z0 + (z0 + z_alpha) / denominator)
        return float(np.clip(adjusted, 0.0, 1.0))

    lo = float(np.quantile(bootstrap_means, adjusted_percentile(0.025)))
    hi = float(np.quantile(bootstrap_means, adjusted_percentile(0.975)))
    return BootstrapCI(point=point, lo=lo, hi=hi, n_resamples=n_resamples)


def mcnemar_pair(
    correct_a: list[bool],
    correct_b: list[bool],
) -> dict[str, float]:
    """McNemar's test on binarized correctness between two models."""
    if len(correct_a) != len(correct_b):
        raise ValueError("correct_a and correct_b must have the same length")
    if not correct_a:
        raise ValueError("mcnemar_pair requires at least one paired observation")

    a_true_b_false = sum(a and not b for a, b in zip(correct_a, correct_b, strict=True))
    a_false_b_true = sum((not a) and b for a, b in zip(correct_a, correct_b, strict=True))
    discordant = a_true_b_false + a_false_b_true

    if discordant == 0:
        statistic = 0.0
        p_value = 1.0
    else:
        statistic = (abs(a_true_b_false - a_false_b_true) - 1) ** 2 / discordant
        smaller_tail = min(a_true_b_false, a_false_b_true)
        tail_probability = sum(
            comb(discordant, k) * 0.5**discordant for k in range(smaller_tail + 1)
        )
        p_value = min(1.0, 2 * tail_probability)

    return {
        "n": float(len(correct_a)),
        "a_true_b_false": float(a_true_b_false),
        "a_false_b_true": float(a_false_b_true),
        "discordant": float(discordant),
        "statistic": float(statistic),
        "p_value": p_value,
    }


def cohens_kappa(labels_a: list[int], labels_b: list[int]) -> float:
    """Cohen's kappa — inter-rater agreement."""
    if len(labels_a) != len(labels_b):
        raise ValueError("labels_a and labels_b must have the same length")
    if not labels_a:
        raise ValueError("cohens_kappa requires at least one paired label")

    labels = sorted(set(labels_a) | set(labels_b))
    n = len(labels_a)
    observed = sum(a == b for a, b in zip(labels_a, labels_b, strict=True)) / n

    expected = 0.0
    for label in labels:
        p_a = labels_a.count(label) / n
        p_b = labels_b.count(label) / n
        expected += p_a * p_b

    if isclose(expected, 1.0):
        return 1.0 if isclose(observed, 1.0) else 0.0
    return float((observed - expected) / (1 - expected))
