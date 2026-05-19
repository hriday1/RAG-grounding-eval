"""Generate markdown and LaTeX results tables.

Reads data/results/*.jsonl, produces:
- tables/gfs_by_model.md (overall GFS with bootstrap CIs)
- tables/gfs_by_model_category.md (stratified by question category)
- tables/pairwise_mcnemar.md (pairwise significance)
- tables/judge_kappa.md (judge reliability on the 50-response set)
- LaTeX variants with the same stem for arXiv extension.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from statistics import mean

from src.eval.schema import EvalResult
from src.eval.scorer import aggregate_judges, grounding_fidelity_score
from src.eval.stats import bootstrap_ci, cohens_kappa, mcnemar_pair


def generate_all_tables(results_dir: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    results = _load_results(results_dir)
    scored = [
        (_result_key(result), _gfs(result), result)
        for result in results
        if result.judge_scores
    ]

    _write_model_table(scored, out_dir / "gfs_by_model.md")
    _write_model_category_table(scored, out_dir / "gfs_by_model_category.md")
    _write_mcnemar_table(scored, out_dir / "pairwise_mcnemar.md")
    _write_judge_kappa_table(results, out_dir / "judge_kappa.md")


def _load_results(results_dir: Path) -> list[EvalResult]:
    results: list[EvalResult] = []
    for path in sorted(results_dir.glob("*.jsonl")):
        with path.open("r", encoding="utf-8") as f:
            for line_number, line in enumerate(f, start=1):
                if not line.strip():
                    continue
                try:
                    results.append(EvalResult.model_validate_json(line))
                except Exception as exc:
                    raise ValueError(f"{path}:{line_number}: invalid EvalResult: {exc}") from exc
    return results


def _result_key(result: EvalResult) -> tuple[str, int]:
    return result.question_id, result.run_index


def _gfs(result: EvalResult) -> float:
    return grounding_fidelity_score(aggregate_judges(result.judge_scores))


def _write_model_table(
    scored: list[tuple[tuple[str, int], float, EvalResult]],
    path: Path,
) -> None:
    grouped: dict[str, list[float]] = defaultdict(list)
    for _key, score, result in scored:
        grouped[result.subject_model].append(score)

    rows = ["| Model | N | Mean GFS | 95% CI |", "|---|---:|---:|---:|"]
    for model, values in sorted(grouped.items()):
        ci = bootstrap_ci(values, n_resamples=min(10_000, max(500, len(values) * 200)))
        rows.append(f"| {model} | {len(values)} | {ci.point:.3f} | [{ci.lo:.3f}, {ci.hi:.3f}] |")
    if not grouped:
        rows.append("| _No scored results found_ | 0 | - | - |")
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    _write_latex_variant(path)


def _write_model_category_table(
    scored: list[tuple[tuple[str, int], float, EvalResult]],
    path: Path,
) -> None:
    grouped: dict[tuple[str, str], list[float]] = defaultdict(list)
    for _key, score, result in scored:
        category = result.question_category or "unknown"
        grouped[(result.subject_model, category)].append(score)

    rows = ["| Model | Category | N | Mean GFS |", "|---|---|---:|---:|"]
    for (model, category), values in sorted(grouped.items()):
        rows.append(f"| {model} | {category} | {len(values)} | {mean(values):.3f} |")
    if not grouped:
        rows.append("| _No scored results found_ | - | 0 | - |")
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    _write_latex_variant(path)


def _write_mcnemar_table(
    scored: list[tuple[tuple[str, int], float, EvalResult]],
    path: Path,
) -> None:
    by_model: dict[str, dict[tuple[str, int], bool]] = defaultdict(dict)
    for key, _score, result in scored:
        correctness = aggregate_judges(result.judge_scores)["correctness"] >= 1.5
        by_model[result.subject_model][key] = correctness

    models = sorted(by_model)
    rows = [
        "| Model A | Model B | Paired N | A correct / B wrong | "
        "A wrong / B correct | p-value |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for i, model_a in enumerate(models):
        for model_b in models[i + 1 :]:
            common = sorted(by_model[model_a].keys() & by_model[model_b].keys())
            if not common:
                rows.append(f"| {model_a} | {model_b} | 0 | - | - | - |")
                continue
            result = mcnemar_pair(
                [by_model[model_a][key] for key in common],
                [by_model[model_b][key] for key in common],
            )
            rows.append(
                f"| {model_a} | {model_b} | {int(result['n'])} | "
                f"{int(result['a_true_b_false'])} | "
                f"{int(result['a_false_b_true'])} | {result['p_value']:.4f} |"
            )
    if len(models) < 2:
        rows.append("| _Need at least two models_ | - | 0 | - | - | - |")
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    _write_latex_variant(path)


def _write_judge_kappa_table(results: list[EvalResult], path: Path) -> None:
    labels: dict[tuple[str, str, str], tuple[list[int], list[int]]] = {}
    for result in results:
        if len(result.judge_scores) < 2:
            continue
        first, second = result.judge_scores[:2]
        pair = " / ".join(sorted([first.judge_model, second.judge_model]))
        for dimension in ("correctness", "grounding", "calibration"):
            key = (pair, first.judge_model, dimension)
            if key not in labels:
                labels[key] = ([], [])
            labels[key][0].append(getattr(first, dimension))
            labels[key][1].append(getattr(second, dimension))

    rows = ["| Judge Pair | Dimension | N | Cohen's kappa |", "|---|---|---:|---:|"]
    for (pair, _first_model, dimension), (left, right) in sorted(labels.items()):
        rows.append(f"| {pair} | {dimension} | {len(left)} | {cohens_kappa(left, right):.3f} |")
    if not labels:
        rows.append("| _No paired judge scores found_ | - | 0 | - |")
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    _write_latex_variant(path)


def _write_latex_variant(markdown_path: Path) -> None:
    rows = markdown_path.read_text(encoding="utf-8").strip().splitlines()
    header_cells = [cell.strip() for cell in rows[0].strip("|").split("|")] if rows else []
    columns = "l" * max(1, len(header_cells))
    latex_lines = ["% Auto-generated from markdown table", f"\\begin{{tabular}}{{{columns}}}"]
    for row in rows:
        if row.startswith("|---"):
            latex_lines.append("\\hline")
            continue
        cells = [cell.strip() for cell in row.strip("|").split("|")]
        latex_lines.append(" & ".join(cells) + r" \\")
    latex_lines.append("\\end{tabular}")
    markdown_path.with_suffix(".tex").write_text("\n".join(latex_lines) + "\n", encoding="utf-8")
