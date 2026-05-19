"""Unit tests for statistical helpers."""

from __future__ import annotations

import pytest

from src.eval.stats import bootstrap_ci, cohens_kappa, mcnemar_pair


def test_cohens_kappa_perfect_agreement() -> None:
    assert cohens_kappa([0, 1, 2], [0, 1, 2]) == 1.0


def test_cohens_kappa_known_value() -> None:
    assert cohens_kappa([0, 0, 1, 1], [0, 1, 1, 1]) == pytest.approx(0.5)


def test_cohens_kappa_validates_lengths() -> None:
    with pytest.raises(ValueError, match="same length"):
        cohens_kappa([1], [1, 2])


def test_mcnemar_pair_counts_discordant_pairs() -> None:
    result = mcnemar_pair(
        correct_a=[True, True, False, False],
        correct_b=[True, False, True, False],
    )

    assert result["a_true_b_false"] == 1.0
    assert result["a_false_b_true"] == 1.0
    assert result["discordant"] == 2.0
    assert result["p_value"] == 1.0


def test_bootstrap_ci_returns_degenerate_interval_for_constant_values() -> None:
    ci = bootstrap_ci([0.75, 0.75, 0.75], n_resamples=100)

    assert ci.point == 0.75
    assert ci.lo == 0.75
    assert ci.hi == 0.75


def test_bootstrap_ci_contains_mean_for_simple_sample() -> None:
    ci = bootstrap_ci([0.0, 1.0, 1.0, 2.0], n_resamples=500)

    assert ci.point == 1.0
    assert ci.lo <= ci.point <= ci.hi
