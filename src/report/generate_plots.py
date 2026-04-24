"""Generate matplotlib figures for the writeup.

Figures planned (Milestone 6):
- Fig. 1: GFS by model, grouped bar chart with 95% CI whiskers
- Fig. 2: GFS by (model × category), 3×4 heatmap
- Fig. 3: Abstention rate on Category 4, bar chart
- Fig. 4: Grounding vs. correctness scatter, per-response
- Fig. 5: Ranking stability under primary vs. equal weighting
"""

from __future__ import annotations

from pathlib import Path


def generate_all_plots(results_dir: Path, out_dir: Path) -> None:
    raise NotImplementedError("Milestone 6")
