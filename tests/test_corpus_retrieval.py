"""Tests for corpus chunking and local retrieval primitives."""

from __future__ import annotations

import json

from src.corpus.build_corpus import build_corpus, chunk_text
from src.corpus.index_corpus import index_chunks, load_chunks
from src.retrieval.embedder import Embedder
from src.retrieval.retriever import Retriever
from src.retrieval.vectorstore import VectorStore


def test_chunk_text_creates_overlapping_stable_chunks() -> None:
    text = "SECTION 1\n" + " ".join(f"token{i}" for i in range(30))

    chunks = chunk_text(text, company="Reliance", fy="FY24", chunk_tokens=10, overlap_tokens=2)

    assert len(chunks) > 1
    assert chunks[0]["chunk_id"].startswith("reliance-FY24-")
    assert chunks[1]["token_start"] == 8


def test_build_corpus_supports_text_fixtures(tmp_path) -> None:
    source = tmp_path / "report.txt"
    source.write_text("SECTION 1\nThe reported figure was 42.", encoding="utf-8")
    sources_yaml = tmp_path / "sources.yaml"
    sources_yaml.write_text(
        f"""
version: 1
companies:
  - name: Reliance
    reports:
      - {{ fy: FY24, url: "{source.as_uri()}", sha256: "TBD", accessed_on: "TBD" }}
""",
        encoding="utf-8",
    )

    chunks = build_corpus(
        sources_yaml=sources_yaml,
        raw_dir=tmp_path / "raw",
        chunks_path=tmp_path / "chunks.jsonl",
        chunk_tokens=20,
        overlap_tokens=0,
    )

    assert len(chunks) == 1
    assert chunks[0]["source_doc"].endswith(".txt")


def test_hashing_embedder_vectorstore_and_retriever_round_trip(tmp_path) -> None:
    embedder = Embedder("hashing:64")
    store = VectorStore(tmp_path / "vectors")
    documents = [
        "The company reported revenue growth and profit margin expansion.",
        "The report discusses cargo volume and port operations.",
    ]
    embeddings = embedder.encode(documents)
    store.add(
        ids=["chunk-profit", "chunk-cargo"],
        embeddings=embeddings,
        documents=documents,
        metadatas=[
            {"source_doc": "fixture-a.pdf", "page": 1},
            {"source_doc": "fixture-b.pdf", "page": 2},
        ],
    )

    results = Retriever(embedder, store, top_k=1).retrieve("profit margin")

    assert len(results) == 1
    assert results[0].chunk_id in {"chunk-profit", "chunk-cargo"}
    assert results[0].source_doc


def test_load_and_index_chunks_from_jsonl(tmp_path) -> None:
    chunks_path = tmp_path / "chunks.jsonl"
    chunks = [
        {
            "chunk_id": "chunk-profit",
            "text": "The company reported profit margin expansion.",
            "source_doc": "fixture.pdf",
            "page": None,
        },
        {
            "chunk_id": "chunk-cargo",
            "text": "The report discusses cargo volume and port operations.",
            "source_doc": "fixture.pdf",
            "page": 2,
        },
    ]
    chunks_path.write_text(
        "\n".join(json.dumps(chunk) for chunk in chunks) + "\n",
        encoding="utf-8",
    )

    loaded = load_chunks(chunks_path)
    count = index_chunks(
        loaded,
        vectorstore_path=tmp_path / "vectors",
        embedding_model="hashing:64",
        index_batch_size=1,
        show_progress=False,
    )

    assert count == 2
