"""Audit question-set coverage and authoring quality."""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path

from src.questions.loader import load_questions
from src.questions.schema import Category, Question


def audit_questions(questions_path: Path, report_path: Path | None = None) -> str:
    """Return a Markdown audit report and optionally write it to disk."""
    questions = load_questions(questions_path)
    report = _render_audit(questions, questions_path)
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(report, encoding="utf-8")
    return report


def _render_audit(questions: list[Question], questions_path: Path) -> str:
    category_counts = Counter(question.category.value for question in questions)
    company_counts = Counter(question.company or "none" for question in questions)
    company_fy_counts = Counter(
        (question.company or "none", question.fiscal_year or "none") for question in questions
    )
    source_counts = Counter(
        source_id for question in questions for source_id in question.gold_source_ids
    )
    issues = _quality_issues(questions, source_counts)

    lines = [
        "# Question Set Audit",
        "",
        f"File: `{questions_path}`",
        f"Total questions: **{len(questions)}**",
        "",
        "## Category Counts",
        "",
        "| Category | Count |",
        "| --- | ---: |",
    ]
    for category in Category:
        lines.append(f"| `{category.value}` | {category_counts.get(category.value, 0)} |")

    lines.extend(
        [
            "",
            "## Company Coverage",
            "",
            "| Company | Questions |",
            "| --- | ---: |",
        ]
    )
    for company, count in sorted(company_counts.items()):
        lines.append(f"| {company} | {count} |")

    lines.extend(
        [
            "",
            "## Company-Year Coverage",
            "",
            "| Company | Fiscal year | Questions |",
            "| --- | --- | ---: |",
        ]
    )
    for (company, fy), count in sorted(company_fy_counts.items()):
        lines.append(f"| {company} | {fy} | {count} |")

    lines.extend(
        [
            "",
            "## Source Usage",
            "",
            f"Unique referenced source chunks: **{len(source_counts)}**",
            "",
            "| Source chunk | Uses |",
            "| --- | ---: |",
        ]
    )
    for source_id, count in source_counts.most_common(15):
        lines.append(f"| `{source_id}` | {count} |")

    lines.extend(
        [
            "",
            "## Review Flags",
            "",
        ]
    )
    if not issues:
        lines.append("No review flags found.")
    else:
        lines.extend(f"- {issue}" for issue in issues)

    return "\n".join(lines) + "\n"


def _quality_issues(
    questions: list[Question],
    source_counts: Counter[str],
) -> list[str]:
    issues: list[str] = []
    seen_text: dict[str, str] = {}
    seen_answers: defaultdict[str, list[str]] = defaultdict(list)

    for question in questions:
        normalized_text = " ".join(question.text.lower().split())
        if normalized_text in seen_text:
            issues.append(f"`{question.id}` duplicates text from `{seen_text[normalized_text]}`.")
        seen_text[normalized_text] = question.id

        if question.gold_answer:
            normalized_answer = " ".join(question.gold_answer.lower().split())
            seen_answers[normalized_answer].append(question.id)

        if "sentence beginning" in question.text.lower():
            issues.append(f"`{question.id}` still uses sentence-beginning template wording.")

        if len(question.text) > 260:
            issues.append(f"`{question.id}` question text is long ({len(question.text)} chars).")

        if question.category != Category.OUT_OF_DOMAIN:
            if not question.gold_citation_quotes:
                issues.append(f"`{question.id}` is answerable but has no citation quotes.")
            if question.gold_answer and len(question.gold_answer) > 800:
                issues.append(
                    f"`{question.id}` gold answer is long ({len(question.gold_answer)} chars)."
                )

        if question.category == Category.OUT_OF_DOMAIN and question.gold_citation_quotes:
            issues.append(f"`{question.id}` is out-of-domain but has citation quotes.")

    for answer, ids in seen_answers.items():
        if len(ids) > 1:
            joined = "`, `".join(ids[:5])
            issues.append(f"Duplicate gold answer appears in `{joined}`.")

    for source_id, count in source_counts.items():
        if count > 4:
            issues.append(f"`{source_id}` is reused {count} times as a gold source.")

    return issues
