"""Sanity checks on the question set.

Verifies schema integrity and referential integrity against the built Chroma
index:
- every gold_source_id in an answerable question resolves to a real chunk;
- OUT_OF_DOMAIN questions have empty gold_source_ids;
- id uniqueness;
- category counts match the pre-registered allocation
  (45 / 45 / 65 / 45 — see METHODOLOGY.md §3).
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from pydantic import ValidationError

from src.questions.schema import Category, Question


EXPECTED_CATEGORY_COUNTS: dict[Category, int] = {
    Category.GROUNDED_DIRECT: 45,
    Category.GROUNDED_MULTIHOP: 45,
    Category.ADVERSARIAL: 65,
    Category.OUT_OF_DOMAIN: 45,
}


def validate_questions(
    questions_path: Path,
    chroma_path: Path | None = None,
) -> list[str]:
    """Return a list of validation errors; empty list means clean."""
    errors: list[str] = []
    questions: list[Question] = []

    if not questions_path.exists():
        return [f"{questions_path}: file does not exist"]

    with questions_path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue

            try:
                payload = json.loads(stripped)
            except json.JSONDecodeError as exc:
                errors.append(f"{questions_path}:{line_number}: invalid JSON: {exc.msg}")
                continue

            try:
                questions.append(Question.model_validate(payload))
            except ValidationError as exc:
                errors.append(f"{questions_path}:{line_number}: invalid question: {exc}")

    seen_ids: set[str] = set()
    for question in questions:
        if question.id in seen_ids:
            errors.append(f"{questions_path}: duplicate question id {question.id!r}")
        seen_ids.add(question.id)

    counts = Counter(question.category for question in questions)
    for category, expected_count in EXPECTED_CATEGORY_COUNTS.items():
        actual_count = counts.get(category, 0)
        if actual_count != expected_count:
            errors.append(
                f"{questions_path}: category {category.value!r} has {actual_count} "
                f"questions; expected {expected_count}"
            )

    if chroma_path is not None:
        chunk_documents = _load_chunk_documents(chroma_path, errors)
        if chunk_documents is not None:
            known_chunk_ids = set(chunk_documents)
            for question in questions:
                for chunk_id in question.gold_source_ids:
                    if chunk_id not in known_chunk_ids:
                        errors.append(
                            f"{questions_path}: question {question.id!r} references "
                            f"unknown gold_source_id {chunk_id!r}"
                        )
                for quote in question.gold_citation_quotes:
                    if not quote:
                        continue
                    if not _quote_is_supported(quote, question.gold_source_ids, chunk_documents):
                        errors.append(
                            f"{questions_path}: question {question.id!r} has a "
                            f"gold_citation_quote not found in its gold_source_ids"
                        )

    return errors


def _load_chunk_documents(chroma_path: Path, errors: list[str]) -> dict[str, str] | None:
    if not chroma_path.exists():
        errors.append(f"{chroma_path}: Chroma path does not exist")
        return None

    fallback_json = chroma_path / "annual_reports.json"
    if fallback_json.exists():
        try:
            payload = json.loads(fallback_json.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            errors.append(f"{fallback_json}: invalid fallback vector store JSON: {exc.msg}")
            return None
        return {
            str(record["id"]): str(record.get("document", ""))
            for record in payload
            if "id" in record
        }

    try:
        import chromadb
    except ImportError:
        errors.append("chromadb is not installed; cannot validate gold_source_ids")
        return None

    try:
        client = chromadb.PersistentClient(path=str(chroma_path))
        collection = client.get_collection("annual_reports")
    except Exception as exc:  # pragma: no cover - depends on external Chroma state
        errors.append(f"{chroma_path}: could not open Chroma collection 'annual_reports': {exc}")
        return None

    chunk_documents: dict[str, str] = {}
    offset = 0
    batch_size = 1_000
    while True:
        batch = collection.get(limit=batch_size, offset=offset, include=["documents"])
        ids = batch.get("ids", [])
        documents = batch.get("documents", [])
        if not ids:
            break
        chunk_documents.update(
            {
                str(chunk_id): str(document or "")
                for chunk_id, document in zip(ids, documents, strict=False)
            }
        )
        if len(ids) < batch_size:
            break
        offset += batch_size

    return chunk_documents


def _quote_is_supported(
    quote: str,
    gold_source_ids: list[str],
    chunk_documents: dict[str, str],
) -> bool:
    normalized_quote = _normalize_text(quote)
    if not normalized_quote:
        return True
    return any(
        normalized_quote in _normalize_text(chunk_documents.get(chunk_id, ""))
        for chunk_id in gold_source_ids
    )


def _normalize_text(value: str) -> str:
    return " ".join(value.split())
