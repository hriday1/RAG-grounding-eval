"""Download, extract, and chunk annual-report PDFs.

Reads `data/corpus/sources.yaml`, fetches each PDF (caching to
`data/corpus/raw/`), extracts text via pypdf with a pdfplumber fallback for
table-heavy pages, and emits 800-token / 100-token-overlap chunks whose IDs
are content-addressed (`{company}-{fy}-{sha1[:8]}`).

See METHODOLOGY.md §2 for the design rationale.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

import yaml


def build_corpus(
    sources_yaml: Path,
    raw_dir: Path,
    chunks_path: Path,
    chunk_tokens: int = 800,
    overlap_tokens: int = 100,
) -> list[dict]:
    """Download/extract/chunk the configured corpus and write chunks JSONL.

    Embedding and vector indexing are handled by the CLI because they depend on
    retrieval configuration. This function keeps corpus construction testable.
    """
    pdf_paths = download_pdfs(sources_yaml, raw_dir)
    source_lookup = _source_lookup(sources_yaml, raw_dir)
    chunks: list[dict] = []

    for pdf_path in pdf_paths:
        company, fy = source_lookup[pdf_path]
        text = extract_text(pdf_path)
        doc_chunks = chunk_text(
            text=text,
            company=company,
            fy=fy,
            chunk_tokens=chunk_tokens,
            overlap_tokens=overlap_tokens,
        )
        for chunk in doc_chunks:
            chunk["source_doc"] = str(pdf_path)
        chunks.extend(doc_chunks)

    chunks_path.parent.mkdir(parents=True, exist_ok=True)
    with chunks_path.open("w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    return chunks


def download_pdfs(sources_yaml: Path, out_dir: Path) -> list[Path]:
    """Download every PDF in sources.yaml to out_dir. Idempotent on checksum."""
    sources = _load_sources(sources_yaml)
    out_dir.mkdir(parents=True, exist_ok=True)
    downloaded: list[Path] = []

    for company in sources.get("companies", []):
        company_name = company["name"]
        for report in company.get("reports", []):
            fy = report["fy"]
            url = report.get("url")
            if not url or url == "TBD":
                continue

            destination = _destination_for_report(out_dir, company_name, fy, url)
            expected_sha = report.get("sha256")
            if destination.exists() and _checksum_matches(destination, expected_sha):
                downloaded.append(destination)
                continue

            _fetch_url(url, destination)
            if not _checksum_matches(destination, expected_sha):
                actual = _sha256(destination)
                raise ValueError(
                    f"{destination}: sha256 mismatch; expected {expected_sha}, got {actual}"
                )
            downloaded.append(destination)

    if not downloaded:
        raise ValueError(
            f"{sources_yaml}: no downloadable PDF URLs found. Fill sources.yaml first."
        )
    return downloaded


def extract_text(pdf_path: Path) -> str:
    """Extract plain text from a PDF (pypdf primary, pdfplumber fallback)."""
    suffix = pdf_path.suffix.lower()
    if suffix in {".txt", ".md"}:
        return pdf_path.read_text(encoding="utf-8")

    if suffix != ".pdf":
        raise ValueError(f"{pdf_path}: expected a PDF, .txt, or .md file")

    text_parts: list[str] = []
    try:
        from pypdf import PdfReader

        reader = PdfReader(str(pdf_path))
        for page in reader.pages:
            page_text = page.extract_text() or ""
            if page_text.strip():
                text_parts.append(page_text)
    except Exception:
        text_parts = []

    text = "\n\n".join(text_parts).strip()
    if text:
        return text

    try:
        import pdfplumber
    except ImportError as exc:
        raise RuntimeError(
            "Could not extract text with pypdf and pdfplumber is not installed"
        ) from exc

    with pdfplumber.open(str(pdf_path)) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text() or ""
            if page_text.strip():
                text_parts.append(page_text)

    text = "\n\n".join(text_parts).strip()
    if not text:
        raise ValueError(f"{pdf_path}: no extractable text found")
    return text


def chunk_text(
    text: str,
    company: str,
    fy: str,
    chunk_tokens: int = 800,
    overlap_tokens: int = 100,
) -> list[dict]:
    """Split text into overlapping token-windowed chunks with stable IDs."""
    if chunk_tokens <= 0:
        raise ValueError("chunk_tokens must be positive")
    if overlap_tokens < 0:
        raise ValueError("overlap_tokens must be non-negative")
    if overlap_tokens >= chunk_tokens:
        raise ValueError("overlap_tokens must be smaller than chunk_tokens")

    tokens = _encode_tokens(text)
    if not tokens:
        return []

    chunks: list[dict] = []
    step = chunk_tokens - overlap_tokens
    for start in range(0, len(tokens), step):
        end = min(start + chunk_tokens, len(tokens))
        chunk_text_value = _decode_tokens(tokens[start:end]).strip()
        if not chunk_text_value:
            continue

        heading = _nearest_heading(chunk_text_value)
        digest = hashlib.sha1(chunk_text_value.encode("utf-8")).hexdigest()[:8]
        chunk_id = f"{_slug(company)}-{fy}-{digest}"
        chunks.append(
            {
                "chunk_id": chunk_id,
                "text": chunk_text_value,
                "company": company,
                "fiscal_year": fy,
                "section_heading": heading,
                "token_start": start,
                "token_end": end,
                "source_doc": None,
                "page": None,
            }
        )

        if end == len(tokens):
            break

    return chunks


def _load_sources(sources_yaml: Path) -> dict:
    with sources_yaml.open("r", encoding="utf-8") as f:
        sources = yaml.safe_load(f) or {}
    if not isinstance(sources, dict) or "companies" not in sources:
        raise ValueError(f"{sources_yaml}: expected a sources.yaml with companies")
    return sources


def _source_lookup(sources_yaml: Path, raw_dir: Path) -> dict[Path, tuple[str, str]]:
    sources = _load_sources(sources_yaml)
    lookup: dict[Path, tuple[str, str]] = {}
    for company in sources.get("companies", []):
        company_name = company["name"]
        for report in company.get("reports", []):
            url = report.get("url")
            if not url or url == "TBD":
                continue
            fy = report["fy"]
            lookup[_destination_for_report(raw_dir, company_name, fy, url)] = (company_name, fy)
    return lookup


def _fetch_url(url: str, destination: Path) -> None:
    parsed = urlparse(url)
    if parsed.scheme == "file":
        source = Path(parsed.path)
        shutil.copyfile(source, destination)
        return

    if parsed.scheme == "" and Path(url).exists():
        shutil.copyfile(Path(url), destination)
        return

    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 rag-grounding-eval/0.1",
            "Accept": "application/pdf,application/octet-stream,*/*;q=0.8",
        },
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        destination.write_bytes(response.read())


def _destination_for_report(out_dir: Path, company: str, fy: str, url: str) -> Path:
    suffix = Path(urlparse(url).path).suffix.lower()
    if suffix not in {".pdf", ".txt", ".md"}:
        suffix = ".pdf"
    return out_dir / f"{_slug(company)}-{fy}{suffix}"


def _checksum_matches(path: Path, expected_sha: str | None) -> bool:
    if not expected_sha or expected_sha == "TBD":
        return True
    return _sha256(path) == expected_sha.lower()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")


def _encode_tokens(text: str) -> list[int] | list[str]:
    try:
        import tiktoken

        return tiktoken.get_encoding("cl100k_base").encode(text)
    except Exception:
        return re.findall(r"\S+", text)


def _decode_tokens(tokens: list[int] | list[str]) -> str:
    if not tokens:
        return ""
    if isinstance(tokens[0], int):
        try:
            import tiktoken

            return tiktoken.get_encoding("cl100k_base").decode(tokens)  # type: ignore[arg-type]
        except Exception:
            pass
    return " ".join(str(token) for token in tokens)


def _nearest_heading(text: str) -> str | None:
    for line in text.splitlines():
        candidate = line.strip()
        if not candidate:
            continue
        if len(candidate) <= 90 and (
            candidate.isupper()
            or re.match(r"^\d+(\.\d+)*\s+\S+", candidate)
            or candidate.endswith(":")
        ):
            return candidate.rstrip(":")
    return None
