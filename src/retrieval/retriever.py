"""Top-k retriever: embed query, search Chroma, return RetrievedChunk records."""

from __future__ import annotations

from src.eval.schema import RetrievedChunk
from src.retrieval.embedder import Embedder
from src.retrieval.vectorstore import VectorStore


class Retriever:
    def __init__(self, embedder: Embedder, store: VectorStore, top_k: int = 5) -> None:
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        self.embedder = embedder
        self.store = store
        self.top_k = top_k

    def retrieve(self, query: str) -> list[RetrievedChunk]:
        embedding = self.embedder.encode([query])[0]
        records = self.store.query(embedding, self.top_k)
        chunks: list[RetrievedChunk] = []
        for record in records:
            metadata = record.get("metadata") or {}
            chunks.append(
                RetrievedChunk(
                    chunk_id=record["chunk_id"],
                    text=record["text"],
                    score=float(record["score"]),
                    source_doc=str(metadata.get("source_doc", "")),
                    page=metadata.get("page"),
                )
            )
        return chunks
