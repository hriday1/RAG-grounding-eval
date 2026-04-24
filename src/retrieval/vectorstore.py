"""ChromaDB wrapper — persistent, file-backed, cosine similarity."""

from __future__ import annotations

from pathlib import Path


class VectorStore:
    """Thin wrapper around a persistent Chroma collection."""

    def __init__(self, path: Path, collection: str = "annual_reports") -> None:
        raise NotImplementedError("Milestone 2")

    def add(
        self,
        ids: list[str],
        embeddings: list[list[float]],
        documents: list[str],
        metadatas: list[dict],
    ) -> None:
        raise NotImplementedError("Milestone 2")

    def query(self, embedding: list[float], top_k: int) -> list[dict]:
        raise NotImplementedError("Milestone 2")
