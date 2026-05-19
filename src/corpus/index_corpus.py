"""Index already-materialized corpus chunks into the configured vector store."""

from __future__ import annotations

import json
from pathlib import Path

from src.retrieval.embedder import Embedder
from src.retrieval.vectorstore import VectorStore


def load_chunks(chunks_path: Path) -> list[dict]:
    """Load corpus chunk JSONL records."""
    chunks: list[dict] = []
    with chunks_path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{chunks_path}:{line_number}: invalid JSON: {exc.msg}") from exc
            if "chunk_id" not in payload or "text" not in payload:
                raise ValueError(f"{chunks_path}:{line_number}: chunk_id and text are required")
            chunks.append(payload)
    if not chunks:
        raise ValueError(f"{chunks_path}: no chunks found")
    return chunks


def index_chunks(
    chunks: list[dict],
    vectorstore_path: Path,
    embedding_model: str = "BAAI/bge-m3",
    embedding_device: str = "cpu",
    torch_num_threads: int | None = None,
    index_batch_size: int = 128,
    encode_batch_size: int = 32,
    show_progress: bool = True,
) -> int:
    """Embed chunks and upsert them into Chroma or the local JSON fallback."""
    if index_batch_size <= 0:
        raise ValueError("index_batch_size must be positive")
    if encode_batch_size <= 0:
        raise ValueError("encode_batch_size must be positive")

    embedder = Embedder(
        embedding_model,
        device=embedding_device,
        torch_num_threads=torch_num_threads,
    )
    store = VectorStore(vectorstore_path)
    iterator = range(0, len(chunks), index_batch_size)
    if show_progress:
        try:
            from tqdm import tqdm

            iterator = tqdm(iterator, desc="Indexing chunks", unit="batch")
        except ImportError:
            pass

    for start in iterator:
        batch = chunks[start : start + index_batch_size]
        embeddings = embedder.encode(
            [str(chunk["text"]) for chunk in batch],
            batch_size=encode_batch_size,
            show_progress_bar=False,
        )
        store.add(
            ids=[str(chunk["chunk_id"]) for chunk in batch],
            embeddings=embeddings,
            documents=[str(chunk["text"]) for chunk in batch],
            metadatas=[
                {key: value for key, value in chunk.items() if key not in {"chunk_id", "text"}}
                for chunk in batch
            ],
        )

    return store.count()
