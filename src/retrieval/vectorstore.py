"""ChromaDB wrapper — persistent, file-backed, cosine similarity."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any


class VectorStore:
    """Thin wrapper around a persistent Chroma collection."""

    def __init__(self, path: Path, collection: str = "annual_reports") -> None:
        self.path = path
        self.collection_name = collection
        self.path.mkdir(parents=True, exist_ok=True)
        self._fallback_path = self.path / f"{collection}.json"
        self._client = None
        self._collection = None

        try:
            import chromadb

            self._client = chromadb.PersistentClient(path=str(path))
            self._collection = self._client.get_or_create_collection(
                name=collection,
                metadata={"hnsw:space": "cosine"},
            )
        except ImportError:
            self._client = None
            self._collection = None

    def add(
        self,
        ids: list[str],
        embeddings: list[list[float]],
        documents: list[str],
        metadatas: list[dict],
    ) -> None:
        lengths = {len(ids), len(embeddings), len(documents), len(metadatas)}
        if len(lengths) != 1:
            raise ValueError("ids, embeddings, documents, and metadatas must align")
        if not ids:
            return

        sanitized_metadatas = [_sanitize_metadata(metadata) for metadata in metadatas]
        if self._collection is not None:
            self._collection.upsert(
                ids=ids,
                embeddings=embeddings,
                documents=documents,
                metadatas=sanitized_metadatas,
            )
            return

        records = {
            record["id"]: record
            for record in _load_fallback_records(self._fallback_path)
        }
        for chunk_id, embedding, document, metadata in zip(
            ids,
            embeddings,
            documents,
            metadatas,
            strict=True,
        ):
            records[chunk_id] = {
                "id": chunk_id,
                "embedding": embedding,
                "document": document,
                "metadata": _sanitize_metadata(metadata),
            }
        _save_fallback_records(self._fallback_path, list(records.values()))

    def query(self, embedding: list[float], top_k: int) -> list[dict]:
        if top_k <= 0:
            raise ValueError("top_k must be positive")

        if self._collection is not None:
            result = self._collection.query(
                query_embeddings=[embedding],
                n_results=top_k,
                include=["documents", "metadatas", "distances"],
            )
            ids = result.get("ids", [[]])[0]
            documents = result.get("documents", [[]])[0]
            metadatas = result.get("metadatas", [[]])[0]
            distances = result.get("distances", [[]])[0]
            return [
                {
                    "chunk_id": chunk_id,
                    "text": document,
                    "metadata": metadata or {},
                    "score": 1.0 - float(distance),
                }
                for chunk_id, document, metadata, distance in zip(
                    ids,
                    documents,
                    metadatas,
                    distances,
                    strict=True,
                )
            ]

        records = _load_fallback_records(self._fallback_path)
        scored = [
            {
                "chunk_id": record["id"],
                "text": record["document"],
                "metadata": record["metadata"],
                "score": _cosine_similarity(embedding, record["embedding"]),
            }
            for record in records
        ]
        scored.sort(key=lambda record: record["score"], reverse=True)
        return scored[:top_k]

    def count(self) -> int:
        """Return the number of indexed records."""
        if self._collection is not None:
            return int(self._collection.count())
        return len(_load_fallback_records(self._fallback_path))


def _load_fallback_records(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    if not isinstance(payload, list):
        raise ValueError(f"{path}: fallback vector store must contain a JSON list")
    return payload


def _save_fallback_records(path: Path, records: list[dict[str, Any]]) -> None:
    path.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")


def _sanitize_metadata(metadata: dict[str, Any]) -> dict[str, str | int | float | bool]:
    sanitized: dict[str, str | int | float | bool] = {}
    for key, value in metadata.items():
        if value is None:
            continue
        if isinstance(value, str | int | float | bool):
            sanitized[str(key)] = value
        else:
            sanitized[str(key)] = str(value)
    return sanitized


def _cosine_similarity(left: list[float], right: list[float]) -> float:
    numerator = sum(a * b for a, b in zip(left, right, strict=False))
    left_norm = math.sqrt(sum(a * a for a in left))
    right_norm = math.sqrt(sum(b * b for b in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return numerator / (left_norm * right_norm)
