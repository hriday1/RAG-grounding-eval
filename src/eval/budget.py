"""Persistent cumulative-spend ledger with a hard cap.

Design (see METHODOLOGY.md §7.2):
- ledger stored as JSON at BUDGET_LEDGER_PATH (env), survives restarts
- every API call appends an entry: timestamp, provider, model, input_tokens,
  output_tokens, cache_read_tokens, cache_write_tokens, usd_cost, run_id
- `check_before_submit(estimated_cost)` raises if cumulative + estimate > cap
- crosses the warning threshold exactly once (idempotent flag in ledger)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


class BudgetExceeded(RuntimeError):
    pass


@dataclass
class LedgerEntry:
    timestamp: str
    provider: str
    model: str
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int
    cache_write_tokens: int
    usd_cost: float
    run_id: str


class BudgetTracker:
    def __init__(self, ledger_path: Path, hard_cap_usd: float, warn_threshold_usd: float) -> None:
        raise NotImplementedError("Milestone 4")

    def cumulative_usd(self) -> float:
        raise NotImplementedError("Milestone 4")

    def check_before_submit(self, estimated_cost_usd: float) -> None:
        """Raise BudgetExceeded if proceeding would cross the hard cap."""
        raise NotImplementedError("Milestone 4")

    def record(self, entry: LedgerEntry) -> None:
        raise NotImplementedError("Milestone 4")

    def print_summary(self) -> None:
        """Print current cumulative spend and remaining budget to stdout."""
        raise NotImplementedError("Milestone 4")
