"""Top-k retriever: embed query, search Chroma, return RetrievedChunk records."""

from __future__ import annotations

from src.eval.schema import RetrievedChunk
from src.retrieval.embedder import Embedder
from src.retrieval.vectorstore import VectorStore


class Retriever:
    def __init__(self, embedder: Embedder, store: VectorStore, top_k: int = 5) -> None:
        raise NotImplementedError("Milestone 2")

    def retrieve(self, query: str) -> list[RetrievedChunk]:
        raise NotImplementedError("Milestone 2")
