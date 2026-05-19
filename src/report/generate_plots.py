"""Generate matplotlib figures for the writeup.

Figures planned (Milestone 6):
- Fig. 1: GFS by model, grouped bar chart with 95% CI whiskers
- Fig. 2: GFS by (model × category), 3×4 heatmap
- Fig. 3: Abstention rate on Category 4, bar chart
- Fig. 4: Grounding vs. correctness scatter, per-response
- Fig. 5: Ranking stability under primary vs. equal weighting
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from statistics import mean

from src.eval.scorer import aggregate_judges, grounding_fidelity_score
from src.report.generate_tables import _load_results


def generate_all_plots(results_dir: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        (out_dir / "plots_unavailable.txt").write_text(
            "matplotlib is not installed; plots were not generated.\n",
            encoding="utf-8",
        )
        return

    results = [result for result in _load_results(results_dir) if result.judge_scores]
    if not results:
        (out_dir / "plots_unavailable.txt").write_text(
            "No scored EvalResult rows found; plots were not generated.\n",
            encoding="utf-8",
        )
        return

    by_model: dict[str, list[float]] = defaultdict(list)
    abstentions: dict[str, list[bool]] = defaultdict(list)
    grounding_values: list[float] = []
    correctness_values: list[float] = []
    for result in results:
        mean_scores = aggregate_judges(result.judge_scores)
        by_model[result.subject_model].append(grounding_fidelity_score(mean_scores))
        grounding_values.append(mean_scores["grounding"])
        correctness_values.append(mean_scores["correctness"])
        if result.question_category == "4_out_of_domain":
            abstentions[result.subject_model].append(result.response.abstained)

    _bar_plot(
        plt,
        labels=list(sorted(by_model)),
        values=[mean(by_model[model]) for model in sorted(by_model)],
        title="GFS by Model",
        ylabel="Mean GFS",
        path=out_dir / "fig1_gfs_by_model.png",
    )

    if abstentions:
        _bar_plot(
            plt,
            labels=list(sorted(abstentions)),
            values=[mean(abstentions[model]) for model in sorted(abstentions)],
            title="Category 4 Abstention Rate",
            ylabel="Abstention Rate",
            path=out_dir / "fig3_abstention_rate.png",
        )

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(grounding_values, correctness_values, alpha=0.6)
    ax.set_title("Grounding vs Correctness")
    ax.set_xlabel("Mean grounding")
    ax.set_ylabel("Mean correctness")
    ax.set_xlim(-0.05, 2.05)
    ax.set_ylim(-0.05, 2.05)
    fig.tight_layout()
    fig.savefig(out_dir / "fig4_grounding_vs_correctness.png", dpi=180)
    plt.close(fig)


def _bar_plot(
    plt,
    labels: list[str],
    values: list[float],
    title: str,
    ylabel: str,
    path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(max(5, len(labels) * 1.2), 4))
    ax.bar(labels, values)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, 1 if values and max(values) <= 1 else max(values, default=1))
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
