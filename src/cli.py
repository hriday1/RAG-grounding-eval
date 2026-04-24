"""Typer CLI entrypoint. Exposes subcommands for corpus, questions, eval, report."""

from __future__ import annotations

import typer

app = typer.Typer(
    name="rge",
    help="rag-grounding-eval command-line interface.",
    no_args_is_help=True,
)

corpus_app = typer.Typer(help="Build and inspect the document corpus.")
questions_app = typer.Typer(help="Author and validate the question set.")
eval_app = typer.Typer(help="Run the evaluation and manage checkpoints.")
report_app = typer.Typer(help="Generate tables and plots from results.")

app.add_typer(corpus_app, name="corpus")
app.add_typer(questions_app, name="questions")
app.add_typer(eval_app, name="eval")
app.add_typer(report_app, name="report")


@corpus_app.command("build")
def corpus_build() -> None:
    """Download PDFs listed in sources.yaml, chunk, embed, and index."""
    raise NotImplementedError("Milestone 2")


@questions_app.command("add")
def questions_add() -> None:
    """Interactive CLI to add a question (category, text, gold answer, ...)."""
    raise NotImplementedError("Milestone 3")


@questions_app.command("validate")
def questions_validate() -> None:
    """Run schema + referential-integrity checks on questions.jsonl."""
    raise NotImplementedError("Milestone 3")


@eval_app.command("run")
def eval_run(dry_run: bool = typer.Option(False, "--dry-run")) -> None:
    """Run the evaluation. Use --dry-run for cost estimate only."""
    raise NotImplementedError("Milestone 4")


@report_app.command("generate")
def report_generate() -> None:
    """Regenerate tables and plots from data/results/."""
    raise NotImplementedError("Milestone 6")


if __name__ == "__main__":
    app()
