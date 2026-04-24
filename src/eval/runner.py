"""Main eval loop.

Responsibilities:
- load questions, config, and build the subject-model × run-index × question grid
- retrieve top-k chunks per question (reused across models + runs for fairness)
- call each subject model via its batch API where available
- stream raw results to data/results/<model>_<run_id>.jsonl as they complete
- resume from checkpoint on restart: skip (question, model, run_index) tuples
  already present in the output file
- enforce the budget gate before every batch submission

See METHODOLOGY.md §7.
"""

from __future__ import annotations

from pathlib import Path


def run_eval(
    questions_path: Path,
    config_path: Path,
    dry_run: bool = False,
    force: bool = False,
) -> None:
    raise NotImplementedError("Milestone 4")
