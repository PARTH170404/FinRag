"""
app/core/ingester.py — PDF/text → chunks → Milvus.
"""
from __future__ import annotations
import hashlib
import json
import re
from pathlib import Path
from dataclasses import dataclass, asdict

from conf.config import rag_cfg


# ─── Data models ─────────────────────────────────────────────────────────────

@dataclass
class Chunk:
    chunk_id: str        # md5 of (source + chunk_index)
    source: str          # original filename
    page: int            # page number (0-indexed)
    chunk_index: int     # position within document
    text: str            # chunk content
    metadata: dict       # extra metadata (author, date, etc.)


# ─── PDF / text loader ───────────────────────────────────────────────────────

def load_document(file_path: str | Path) -> list[dict]:
    """
    Load a PDF or .txt file.
    Returns a list of {"page": int, "text": str} dicts.
    """
    path = Path(file_path)
    suffix = path.suffix.lower()

    if suffix == ".pdf":
        return _load_pdf(path)
    elif suffix in {".txt", ".md"}:
        return _load_text(path)
    else:
        raise ValueError(f"Unsupported file type: {suffix}")


def _load_pdf(path: Path) -> list[dict]:
    try:
        import pdfplumber
        pages = []
        with pdfplumber.open(path) as pdf:
            for i, page in enumerate(pdf.pages):
                text = page.extract_text() or ""
                if text.strip():
                    pages.append({"page": i, "text": text})
        return pages
    except ImportError:
        # Fallback: PyMuPDF
        import fitz  # type: ignore
        doc = fitz.open(str(path))
        return [
            {"page": i, "text": page.get_text()}
            for i, page in enumerate(doc)
            if page.get_text().strip()
        ]


def _load_text(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    return [{"page": 0, "text": text}]


# ─── Chunker ─────────────────────────────────────────────────────────────────

def chunk_pages(
    pages: list[dict],
    source: str,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
    metadata: dict | None = None,
) -> list[Chunk]:
    """
    Split page texts into overlapping chunks.
    Uses sentence-aware splitting when possible.
    """
    size = chunk_size or rag_cfg.CHUNK_SIZE
    overlap = chunk_overlap or rag_cfg.CHUNK_OVERLAP
    meta = metadata or {}

    chunks: list[Chunk] = []
    idx = 0

    for page_dict in pages:
        page_num = page_dict["page"]
        text = _clean_text(page_dict["text"])

        # Split into sentences first, then combine into chunks
        sentences = _split_sentences(text)
        buffer = ""

        for sentence in sentences:
            if len(buffer) + len(sentence) <= size:
                buffer += " " + sentence if buffer else sentence
            else:
                if buffer.strip():
                    chunks.append(_make_chunk(buffer.strip(), source, page_num, idx, meta))
                    idx += 1
                    # Keep overlap
                    overlap_text = buffer[-overlap:] if len(buffer) > overlap else buffer
                    buffer = overlap_text + " " + sentence
                else:
                    buffer = sentence

        if buffer.strip():
            chunks.append(_make_chunk(buffer.strip(), source, page_num, idx, meta))
            idx += 1

    return chunks


def _make_chunk(text: str, source: str, page: int, idx: int, meta: dict) -> Chunk:
    chunk_id = hashlib.md5(f"{source}_{idx}".encode()).hexdigest()
    return Chunk(
        chunk_id=chunk_id,
        source=source,
        page=page,
        chunk_index=idx,
        text=text,
        metadata=meta,
    )


def _clean_text(text: str) -> str:
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # de-hyphenate
    return text.strip()


def _split_sentences(text: str) -> list[str]:
    """Simple regex sentence splitter."""
    sentences = re.split(r"(?<=[.!?])\s+", text)
    return [s.strip() for s in sentences if s.strip()]


# ─── Full pipeline ────────────────────────────────────────────────────────────

def ingest_file(file_path: str | Path, metadata: dict | None = None) -> list[Chunk]:
    """Load → chunk. Returns chunk list (not yet stored in Milvus)."""
    path = Path(file_path)
    pages = load_document(path)
    chunks = chunk_pages(pages, source=path.name, metadata=metadata or {})
    print(f"[Ingester] {path.name}: {len(pages)} pages → {len(chunks)} chunks")
    return chunks
