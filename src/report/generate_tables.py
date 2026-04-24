"""Generate markdown and LaTeX results tables.

Reads data/results/*.jsonl, produces:
- tables/gfs_by_model.md (overall GFS with bootstrap CIs)
- tables/gfs_by_model_category.md (stratified by question category)
- tables/pairwise_mcnemar.md (pairwise significance)
- tables/judge_kappa.md (judge reliability on the 50-response set)
- LaTeX variants with the same stem for arXiv extension.
"""

from __future__ import annotations

from pathlib import Path


def generate_all_tables(results_dir: Path, out_dir: Path) -> None:
    raise NotImplementedError("Milestone 6")
