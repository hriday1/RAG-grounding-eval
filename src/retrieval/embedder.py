"""BAAI/bge-m3 embedder wrapper. CPU-only by default."""

from __future__ import annotations

import hashlib
import math
import os
import re


class Embedder:
    """Wraps sentence-transformers for batched encoding of chunks and queries."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-m3",
        device: str = "cpu",
        torch_num_threads: int | None = None,
    ) -> None:
        self.model_name = model_name
        self._model = None
        if model_name.startswith("hashing"):
            self._dimension = _parse_hashing_dimension(model_name)
            return

        _configure_torch_threads(torch_num_threads)
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "sentence-transformers is not installed. Install project dependencies "
                "or use model_name='hashing:384' for local deterministic embeddings."
            ) from exc

        self._model = SentenceTransformer(model_name, device=device)

    def encode(
        self,
        texts: list[str],
        batch_size: int = 32,
        show_progress_bar: bool = False,
    ) -> list[list[float]]:
        if not texts:
            return []
        if self._model is None:
            return [_hashing_embedding(text, self._dimension) for text in texts]

        embeddings = self._model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=show_progress_bar,
        )
        return [embedding.tolist() for embedding in embeddings]


def _parse_hashing_dimension(model_name: str) -> int:
    parts = model_name.split(":", 1)
    if len(parts) == 1:
        return 384
    dimension = int(parts[1])
    if dimension <= 0:
        raise ValueError("hashing embedding dimension must be positive")
    return dimension


def _configure_torch_threads(torch_num_threads: int | None) -> None:
    if torch_num_threads is None:
        env_value = os.getenv("RGE_TORCH_NUM_THREADS")
        torch_num_threads = int(env_value) if env_value else None
    if torch_num_threads is None:
        return
    if torch_num_threads <= 0:
        raise ValueError("torch_num_threads must be positive")
    try:
        import torch

        torch.set_num_threads(torch_num_threads)
    except ImportError:
        return


def _hashing_embedding(text: str, dimension: int) -> list[float]:
    vector = [0.0] * dimension
    for token in re.findall(r"[A-Za-z0-9_]+", text.lower()):
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        bucket = int.from_bytes(digest[:4], "big") % dimension
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        vector[bucket] += sign

    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0:
        return vector
    return [value / norm for value in vector]
