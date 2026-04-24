"""BAAI/bge-m3 embedder wrapper. CPU-only by default."""

from __future__ import annotations


class Embedder:
    """Wraps sentence-transformers for batched encoding of chunks and queries."""

    def __init__(self, model_name: str = "BAAI/bge-m3") -> None:
        raise NotImplementedError("Milestone 2")

    def encode(self, texts: list[str]) -> list[list[float]]:
        raise NotImplementedError("Milestone 2")
