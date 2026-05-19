"""Test the persistent cumulative-spend ledger and hard-cap gate."""

from __future__ import annotations

import json

import pytest

from src.eval.budget import BudgetExceeded, BudgetTracker, LedgerEntry


def _entry(cost: float, run_id: str = "run-1") -> LedgerEntry:
    return LedgerEntry(
        timestamp="2026-04-23T00:00:00+00:00",
        provider="openai",
        model="gpt-5.4",
        input_tokens=100,
        output_tokens=50,
        cache_read_tokens=0,
        cache_write_tokens=0,
        usd_cost=cost,
        run_id=run_id,
    )


def test_budget_tracker_initializes_and_persists_ledger(tmp_path) -> None:
    ledger_path = tmp_path / "budget.json"
    tracker = BudgetTracker(ledger_path, hard_cap_usd=10.0, warn_threshold_usd=5.0)

    assert ledger_path.exists()
    assert tracker.cumulative_usd() == 0.0

    tracker.record(_entry(2.5))

    reloaded = BudgetTracker(ledger_path, hard_cap_usd=10.0, warn_threshold_usd=5.0)
    assert reloaded.cumulative_usd() == 2.5


def test_budget_tracker_blocks_estimates_over_hard_cap(tmp_path) -> None:
    tracker = BudgetTracker(tmp_path / "budget.json", hard_cap_usd=10.0, warn_threshold_usd=5.0)
    tracker.record(_entry(4.0))

    with pytest.raises(BudgetExceeded, match="exceed budget"):
        tracker.check_before_submit(6.01)


def test_budget_warning_is_idempotent(tmp_path, capsys) -> None:
    ledger_path = tmp_path / "budget.json"
    tracker = BudgetTracker(ledger_path, hard_cap_usd=10.0, warn_threshold_usd=5.0)

    tracker.record(_entry(5.0, run_id="run-1"))
    tracker.record(_entry(1.0, run_id="run-2"))

    output = capsys.readouterr().out
    assert output.count("Warning:") == 1

    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    assert ledger["warned"] is True


def test_budget_tracker_rejects_negative_costs(tmp_path) -> None:
    tracker = BudgetTracker(tmp_path / "budget.json", hard_cap_usd=10.0, warn_threshold_usd=5.0)

    with pytest.raises(ValueError, match="non-negative"):
        tracker.check_before_submit(-0.01)

    with pytest.raises(ValueError, match="non-negative"):
        tracker.record(_entry(-0.01))
