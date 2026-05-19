"""Persistent cumulative-spend ledger with a hard cap.

Design (see METHODOLOGY.md §7.2):
- ledger stored as JSON at BUDGET_LEDGER_PATH (env), survives restarts
- every API call appends an entry: timestamp, provider, model, input_tokens,
  output_tokens, cache_read_tokens, cache_write_tokens, usd_cost, run_id
- `check_before_submit(estimated_cost)` raises if cumulative + estimate > cap
- crosses the warning threshold exactly once (idempotent flag in ledger)
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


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
        if hard_cap_usd <= 0:
            raise ValueError("hard_cap_usd must be positive")
        if warn_threshold_usd < 0:
            raise ValueError("warn_threshold_usd must be non-negative")
        if warn_threshold_usd > hard_cap_usd:
            raise ValueError("warn_threshold_usd cannot exceed hard_cap_usd")

        self.ledger_path = ledger_path
        self.hard_cap_usd = hard_cap_usd
        self.warn_threshold_usd = warn_threshold_usd
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        self._ledger = self._load_or_init()

    def cumulative_usd(self) -> float:
        return float(sum(entry["usd_cost"] for entry in self._ledger["entries"]))

    def check_before_submit(self, estimated_cost_usd: float) -> None:
        """Raise BudgetExceeded if proceeding would cross the hard cap."""
        if estimated_cost_usd < 0:
            raise ValueError("estimated_cost_usd must be non-negative")

        projected = self.cumulative_usd() + estimated_cost_usd
        if projected > self.hard_cap_usd:
            raise BudgetExceeded(
                f"Estimated spend would exceed budget: current=${self.cumulative_usd():.2f}, "
                f"estimate=${estimated_cost_usd:.2f}, hard_cap=${self.hard_cap_usd:.2f}"
            )
        self._maybe_warn(projected)

    def record(self, entry: LedgerEntry) -> None:
        if entry.usd_cost < 0:
            raise ValueError("entry.usd_cost must be non-negative")
        self._ledger["entries"].append(asdict(entry))
        self._maybe_warn(self.cumulative_usd())
        self._save()

    def print_summary(self) -> None:
        """Print current cumulative spend and remaining budget to stdout."""
        cumulative = self.cumulative_usd()
        remaining = self.hard_cap_usd - cumulative
        print(
            f"Budget: spent ${cumulative:.2f} / ${self.hard_cap_usd:.2f}; "
            f"remaining ${remaining:.2f}"
        )

    def _load_or_init(self) -> dict[str, Any]:
        if not self.ledger_path.exists():
            ledger: dict[str, Any] = {
                "version": 1,
                "created_at": datetime.now(UTC).isoformat(),
                "warned": False,
                "entries": [],
            }
            self.ledger_path.write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8")
            return ledger

        with self.ledger_path.open("r", encoding="utf-8") as f:
            ledger = json.load(f)

        if not isinstance(ledger, dict):
            raise ValueError(f"{self.ledger_path}: budget ledger must be a JSON object")
        ledger.setdefault("version", 1)
        ledger.setdefault("created_at", datetime.now(UTC).isoformat())
        ledger.setdefault("warned", False)
        ledger.setdefault("entries", [])
        if not isinstance(ledger["entries"], list):
            raise ValueError(f"{self.ledger_path}: entries must be a list")
        return ledger

    def _maybe_warn(self, projected_usd: float) -> None:
        if projected_usd >= self.warn_threshold_usd and not self._ledger["warned"]:
            print(
                f"Warning: projected spend ${projected_usd:.2f} has crossed "
                f"the warning threshold ${self.warn_threshold_usd:.2f}"
            )
            self._ledger["warned"] = True
            self._save()

    def _save(self) -> None:
        self.ledger_path.write_text(json.dumps(self._ledger, indent=2) + "\n", encoding="utf-8")
