"""Typer CLI entrypoint. Exposes subcommands for corpus, questions, eval, report."""

from __future__ import annotations

import json
from pathlib import Path

import typer
from rich.console import Console

from src.corpus.build_corpus import build_corpus
from src.corpus.index_corpus import index_chunks, load_chunks
from src.eval.runner import run_eval
from src.human_labels.loader import load_human_labels
from src.human_labels.validate import (
    agreement_report_markdown,
    compute_pairwise_agreement,
    validate_human_labels,
)
from src.questions.audit import audit_questions
from src.questions.generate_benchmark import generate_benchmark
from src.questions.validate import validate_questions
from src.report.generate_plots import generate_all_plots
from src.report.generate_tables import generate_all_tables
from src.retrieval.embedder import Embedder
from src.retrieval.retriever import Retriever
from src.retrieval.vectorstore import VectorStore

app = typer.Typer(
    name="rge",
    help="rag-grounding-eval command-line interface.",
    no_args_is_help=True,
)
console = Console()

corpus_app = typer.Typer(help="Build and inspect the document corpus.")
questions_app = typer.Typer(help="Author and validate the question set.")
eval_app = typer.Typer(help="Run the evaluation and manage checkpoints.")
report_app = typer.Typer(help="Generate tables and plots from results.")
human_labels_app = typer.Typer(help="Validate human labels and annotator agreement.")

app.add_typer(corpus_app, name="corpus")
app.add_typer(questions_app, name="questions")
app.add_typer(eval_app, name="eval")
app.add_typer(report_app, name="report")
app.add_typer(human_labels_app, name="human-labels")


@corpus_app.command("build")
def corpus_build(
    sources_yaml: str = typer.Option(
        "data/corpus/sources.yaml",
        "--sources-yaml",
        help="Path to the corpus source manifest.",
    ),
    raw_dir: str = typer.Option(
        "data/corpus/raw",
        "--raw-dir",
        help="Directory for downloaded PDFs.",
    ),
    chunks_path: str = typer.Option(
        "data/corpus/chunks.jsonl",
        "--chunks-path",
        help="Output JSONL path for extracted chunks.",
    ),
    vectorstore_path: str = typer.Option(
        "data/vectorstore/chroma",
        "--vectorstore-path",
        help="Persistent Chroma path, or JSON fallback path if Chroma is unavailable.",
    ),
    embedding_model: str = typer.Option(
        "BAAI/bge-m3",
        "--embedding-model",
        help="Embedding model name. Use 'hashing:384' for dependency-light local testing.",
    ),
    embedding_device: str = typer.Option(
        "cpu",
        "--embedding-device",
        help="SentenceTransformers device, for example 'cpu' or 'mps'.",
    ),
    torch_num_threads: int | None = typer.Option(
        None,
        "--torch-num-threads",
        help="Optional torch CPU thread count for local embedding builds.",
    ),
    index_batch_size: int = typer.Option(
        128,
        "--index-batch-size",
        help="Number of chunks to embed/upsert per vector-store batch.",
    ),
    encode_batch_size: int = typer.Option(
        32,
        "--encode-batch-size",
        help="SentenceTransformers encode batch size.",
    ),
    chunk_tokens: int = typer.Option(800, "--chunk-tokens"),
    overlap_tokens: int = typer.Option(100, "--overlap-tokens"),
) -> None:
    """Download PDFs listed in sources.yaml, chunk, embed, and index."""
    chunks = build_corpus(
        sources_yaml=Path(sources_yaml),
        raw_dir=Path(raw_dir),
        chunks_path=Path(chunks_path),
        chunk_tokens=chunk_tokens,
        overlap_tokens=overlap_tokens,
    )
    count = index_chunks(
        chunks=chunks,
        vectorstore_path=Path(vectorstore_path),
        embedding_model=embedding_model,
        embedding_device=embedding_device,
        torch_num_threads=torch_num_threads,
        index_batch_size=index_batch_size,
        encode_batch_size=encode_batch_size,
    )
    console.print(f"[green]Built {len(chunks)} chunks and indexed {count} records.[/green]")


@corpus_app.command("index")
def corpus_index(
    chunks_path: str = typer.Option(
        "data/corpus/chunks.jsonl",
        "--chunks-path",
        help="Existing chunk JSONL path to index.",
    ),
    vectorstore_path: str = typer.Option(
        "data/vectorstore/chroma",
        "--vectorstore-path",
        help="Persistent Chroma path, or JSON fallback path if Chroma is unavailable.",
    ),
    embedding_model: str = typer.Option(
        "BAAI/bge-m3",
        "--embedding-model",
        help="Embedding model name. Use 'hashing:384' for dependency-light local testing.",
    ),
    embedding_device: str = typer.Option(
        "cpu",
        "--embedding-device",
        help="SentenceTransformers device, for example 'cpu' or 'mps'.",
    ),
    torch_num_threads: int | None = typer.Option(
        None,
        "--torch-num-threads",
        help="Optional torch CPU thread count for local embedding builds.",
    ),
    index_batch_size: int = typer.Option(
        128,
        "--index-batch-size",
        help="Number of chunks to embed/upsert per vector-store batch.",
    ),
    encode_batch_size: int = typer.Option(
        32,
        "--encode-batch-size",
        help="SentenceTransformers encode batch size.",
    ),
) -> None:
    """Embed and index an existing chunk JSONL file without re-extracting PDFs."""
    chunks = load_chunks(Path(chunks_path))
    count = index_chunks(
        chunks=chunks,
        vectorstore_path=Path(vectorstore_path),
        embedding_model=embedding_model,
        embedding_device=embedding_device,
        torch_num_threads=torch_num_threads,
        index_batch_size=index_batch_size,
        encode_batch_size=encode_batch_size,
    )
    console.print(f"[green]Indexed {count} records into {vectorstore_path}.[/green]")


@corpus_app.command("search")
def corpus_search(
    query: str = typer.Argument(..., help="Search query to run against the corpus index."),
    vectorstore_path: str = typer.Option(
        "data/vectorstore/chroma",
        "--vectorstore-path",
        help="Persistent Chroma path, or JSON fallback directory.",
    ),
    embedding_model: str = typer.Option(
        "BAAI/bge-m3",
        "--embedding-model",
        help="Embedding model name. Use 'hashing:384' with the local fallback index.",
    ),
    top_k: int = typer.Option(5, "--top-k", help="Number of chunks to return."),
    excerpt_chars: int = typer.Option(
        500,
        "--excerpt-chars",
        help="Maximum excerpt length per retrieved chunk.",
    ),
) -> None:
    """Search the built corpus index and print chunk IDs for question authoring."""
    retriever = Retriever(
        Embedder(embedding_model),
        VectorStore(Path(vectorstore_path)),
        top_k=top_k,
    )
    results = retriever.retrieve(query)
    if not results:
        console.print("[yellow]No chunks found.[/yellow]")
        return

    for rank, chunk in enumerate(results, start=1):
        excerpt = chunk.text.replace("\n", " ").strip()
        if len(excerpt) > excerpt_chars:
            excerpt = excerpt[: excerpt_chars - 1].rstrip() + "…"
        console.print(
            f"[bold]{rank}. {chunk.chunk_id}[/bold] "
            f"score={chunk.score:.4f} source={chunk.source_doc}"
        )
        console.print(excerpt)
        console.print()


@corpus_app.command("stats")
def corpus_stats(
    chunks_path: str = typer.Option(
        "data/corpus/chunks.jsonl",
        "--chunks-path",
        help="Chunk JSONL path to summarize.",
    ),
) -> None:
    """Print chunk counts by company and fiscal year."""
    path = Path(chunks_path)
    if not path.exists():
        console.print(f"[red]ERROR[/red] {path} does not exist.")
        raise typer.Exit(code=1)

    counts: dict[tuple[str, str], int] = {}
    total = 0
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            payload = json.loads(line)
            key = (str(payload.get("company", "unknown")), str(payload.get("fiscal_year", "")))
            counts[key] = counts.get(key, 0) + 1
            total += 1

    console.print(f"[bold]Total chunks:[/bold] {total}")
    for (company, fy), count in sorted(counts.items()):
        console.print(f"{company} {fy}: {count}")


@questions_app.command("add")
def questions_add(
    questions_path: str = typer.Option(
        "data/questions/questions.jsonl",
        "--questions-path",
        help="Path to append the authored question.",
    ),
) -> None:
    """Interactive CLI to add a question (category, text, gold answer, ...)."""
    path = Path(questions_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    category = typer.prompt(
        "Category",
        default="1_grounded_direct",
    )
    expected_behavior = typer.prompt("Expected behavior", default="answer")
    gold_answer = typer.prompt("Gold answer (blank for null)", default="")
    gold_source_ids = typer.prompt("Gold source IDs, comma-separated", default="")
    gold_citation_quotes = typer.prompt("Gold citation quotes, pipe-separated", default="")
    payload = {
        "id": typer.prompt("Question ID"),
        "category": category,
        "text": typer.prompt("Question text"),
        "gold_answer": gold_answer or None,
        "gold_source_ids": [item.strip() for item in gold_source_ids.split(",") if item.strip()],
        "gold_citation_quotes": [
            item.strip() for item in gold_citation_quotes.split("|") if item.strip()
        ],
        "expected_behavior": expected_behavior,
        "company": typer.prompt("Company (blank for null)", default="") or None,
        "fiscal_year": typer.prompt("Fiscal year FY23/FY24 (blank for null)", default="") or None,
        "difficulty": typer.prompt("Difficulty", default="medium"),
        "authoring_notes": typer.prompt("Authoring notes (blank for null)", default="") or None,
        "version": 1,
    }
    path.open("a", encoding="utf-8").write(json.dumps(payload, ensure_ascii=False) + "\n")
    console.print(f"[green]Appended question to {path}.[/green]")


@questions_app.command("generate-seed")
def questions_generate_seed(
    chunks_path: str = typer.Option(
        "data/corpus/chunks.jsonl",
        "--chunks-path",
        help="Chunk JSONL path to mine for source-backed question rows.",
    ),
    questions_path: str = typer.Option(
        "data/questions/questions.jsonl",
        "--questions-path",
        help="Output JSONL benchmark path.",
    ),
    overwrite: bool = typer.Option(
        False,
        "--overwrite",
        help="Replace an existing questions file.",
    ),
) -> None:
    """Generate a complete source-backed seed benchmark from corpus chunks."""
    questions = generate_benchmark(
        chunks_path=Path(chunks_path),
        questions_path=Path(questions_path),
        overwrite=overwrite,
    )
    console.print(f"[green]Wrote {len(questions)} questions to {questions_path}.[/green]")


@questions_app.command("audit")
def questions_audit(
    questions_path: str = typer.Option(
        "data/questions/questions.jsonl",
        "--questions-path",
        help="Question JSONL file to audit.",
    ),
    report_path: str | None = typer.Option(
        "data/questions/audit.md",
        "--report-path",
        help="Markdown report path. Pass an empty string to print only.",
    ),
) -> None:
    """Audit benchmark coverage, duplication, and review flags."""
    output_path = Path(report_path) if report_path else None
    report = audit_questions(
        questions_path=Path(questions_path),
        report_path=output_path,
    )
    if output_path is None:
        console.print(report)
    else:
        console.print(f"[green]Wrote question audit to {output_path}.[/green]")


@questions_app.command("validate")
def questions_validate(
    questions_path: str = typer.Option(
        "data/questions/questions.jsonl",
        "--questions-path",
        help="Path to the JSONL question set.",
    ),
    chroma_path: str | None = typer.Option(
        None,
        "--chroma-path",
        help="Optional ChromaDB path for gold_source_id referential checks.",
    ),
) -> None:
    """Run schema + referential-integrity checks on questions.jsonl."""
    errors = validate_questions(
        questions_path=Path(questions_path),
        chroma_path=Path(chroma_path) if chroma_path else None,
    )
    if errors:
        for error in errors:
            console.print(f"[red]ERROR[/red] {error}")
        raise typer.Exit(code=1)
    console.print("[green]Question set validation passed.[/green]")


@human_labels_app.command("validate")
def human_labels_validate(
    labels_path: str = typer.Option(
        "data/human_labels/labels.jsonl",
        "--labels-path",
        help="Human-label JSONL file to validate.",
    ),
    results_dir: str | None = typer.Option(
        None,
        "--results-dir",
        help="Optional eval results directory for response-key reference checks.",
    ),
    expected_annotators_per_item: int = typer.Option(
        2,
        "--expected-annotators-per-item",
        help="Expected labels per evaluated response. Use 0 to skip this check.",
    ),
) -> None:
    """Validate human labels and optional references to EvalResult rows."""
    errors = validate_human_labels(
        labels_path=Path(labels_path),
        results_dir=Path(results_dir) if results_dir else None,
        expected_annotators_per_item=expected_annotators_per_item,
    )
    if errors:
        for error in errors:
            console.print(f"[red]ERROR[/red] {error}")
        raise typer.Exit(code=1)
    console.print("[green]Human-label validation passed.[/green]")


@human_labels_app.command("agreement")
def human_labels_agreement(
    labels_path: str = typer.Option(
        "data/human_labels/labels.jsonl",
        "--labels-path",
        help="Human-label JSONL file to summarize.",
    ),
    report_path: str | None = typer.Option(
        "data/human_labels/agreement.md",
        "--report-path",
        help="Markdown report path. Pass an empty string to print only.",
    ),
) -> None:
    """Compute pairwise Cohen's kappa for human annotators."""
    labels = load_human_labels(Path(labels_path))
    report = agreement_report_markdown(compute_pairwise_agreement(labels))
    output_path = Path(report_path) if report_path else None
    if output_path is None:
        console.print(report)
    else:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(report, encoding="utf-8")
        console.print(f"[green]Wrote human-label agreement to {output_path}.[/green]")


@eval_app.command("run")
def eval_run(
    config_path: str = typer.Option(
        "configs/published.yaml",
        "--config",
        help="Run configuration YAML.",
    ),
    questions_path: str | None = typer.Option(
        None,
        "--questions-path",
        help="Override the config question path.",
    ),
    dry_run: bool = typer.Option(False, "--dry-run"),
    force: bool = typer.Option(False, "--force"),
) -> None:
    """Run the evaluation. Use --dry-run for cost estimate only."""
    run_eval(
        questions_path=Path(questions_path) if questions_path else None,
        config_path=Path(config_path),
        dry_run=dry_run,
        force=force,
    )


@report_app.command("generate")
def report_generate(
    results_dir: str = typer.Option("data/results", "--results-dir"),
    out_dir: str = typer.Option("data/report", "--out-dir"),
) -> None:
    """Regenerate tables and plots from data/results/."""
    output = Path(out_dir)
    generate_all_tables(Path(results_dir), output / "tables")
    generate_all_plots(Path(results_dir), output / "figures")
    console.print(f"[green]Generated report artifacts in {output}.[/green]")


if __name__ == "__main__":
    app()
