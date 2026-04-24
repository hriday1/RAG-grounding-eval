"""Download, extract, and chunk annual-report PDFs.

Reads `data/corpus/sources.yaml`, fetches each PDF (caching to
`data/corpus/raw/`), extracts text via pypdf with a pdfplumber fallback for
table-heavy pages, and emits 800-token / 100-token-overlap chunks whose IDs
are content-addressed (`{company}-{fy}-{sha1[:8]}`).

See METHODOLOGY.md §2 for the design rationale.
"""

from __future__ import annotations

from pathlib import Path


def download_pdfs(sources_yaml: Path, out_dir: Path) -> list[Path]:
    """Download every PDF in sources.yaml to out_dir. Idempotent on checksum."""
    raise NotImplementedError("Milestone 2")


def extract_text(pdf_path: Path) -> str:
    """Extract plain text from a PDF (pypdf primary, pdfplumber fallback)."""
    raise NotImplementedError("Milestone 2")


def chunk_text(
    text: str,
    company: str,
    fy: str,
    chunk_tokens: int = 800,
    overlap_tokens: int = 100,
) -> list[dict]:
    """Split text into overlapping token-windowed chunks with stable IDs."""
    raise NotImplementedError("Milestone 2")
