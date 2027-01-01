"""
ingestion.py – PDF parsing and chunking.

Reads every *.pdf in the configured directory, splits each page's text into
overlapping chunks, and returns them as a list of dicts ready for embedding.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

import pymupdf  # PyMuPDF

logger = logging.getLogger("docuquery.ingestion")

# ── Data model ─────────────────────────────────────────────────────────────────

@dataclass
class DocumentChunk:
    """A single piece of text extracted from a PDF."""
    text:          str
    doc_name:      str          # original filename, e.g. "report_2024.pdf"
    page_number:   int          # 1-indexed
    chunk_index:   int          # position within the page
    total_pages:   int
    metadata:      dict = field(default_factory=dict)

    @property
    def source_ref(self) -> str:
        return f"{self.doc_name} – page {self.page_number}"


# ── Ingester ───────────────────────────────────────────────────────────────────

class DocumentIngester:
    """
    Parses PDFs with PyMuPDF and splits page text into fixed-size overlapping
    chunks.  Overlap ensures context is not lost at chunk boundaries.
    """

    def __init__(
        self,
        pdfs_dir: Path | str,
        chunk_size: int  = 600,   # characters per chunk
        chunk_overlap: int = 100, # overlap between consecutive chunks
    ) -> None:
        self.pdfs_dir     = Path(pdfs_dir)
        self.chunk_size   = chunk_size
        self.chunk_overlap = chunk_overlap

    # ── Public API ──────────────────────────────────────────────────────────────

    def ingest_all(self) -> List[DocumentChunk]:
        """Ingest all PDFs in the configured directory."""
        all_chunks: List[DocumentChunk] = []
        pdf_files = sorted(self.pdfs_dir.glob("*.pdf"))

        if not pdf_files:
            logger.warning("No PDF files found in %s", self.pdfs_dir)
            return all_chunks

        for pdf_path in pdf_files:
            logger.info("  Parsing '%s'…", pdf_path.name)
            try:
                chunks = self._ingest_file(pdf_path)
                all_chunks.extend(chunks)
                logger.info("    → %d chunks from %s", len(chunks), pdf_path.name)
            except Exception as exc:
                logger.error("  Failed to parse '%s': %s", pdf_path.name, exc)

        return all_chunks

    def ingest_file(self, pdf_path: Path | str) -> List[DocumentChunk]:
        """Ingest a single PDF file."""
        return self._ingest_file(Path(pdf_path))

    # ── Private helpers ─────────────────────────────────────────────────────────

    def _ingest_file(self, pdf_path: Path) -> List[DocumentChunk]:
        chunks: List[DocumentChunk] = []

        doc = pymupdf.open(str(pdf_path))
        total_pages = doc.page_count
        doc_name    = pdf_path.name

        for page_num in range(total_pages):
            page     = doc[page_num]
            raw_text = page.get_text("text")
            clean    = self._clean_text(raw_text)

            if not clean:
                continue

            page_chunks = self._split_text(clean)
            for idx, chunk_text in enumerate(page_chunks):
                chunks.append(
                    DocumentChunk(
                        text        = chunk_text,
                        doc_name    = doc_name,
                        page_number = page_num + 1,    # 1-indexed
                        chunk_index = idx,
                        total_pages = total_pages,
                        metadata    = {"source": doc_name, "page": page_num + 1},
                    )
                )

        doc.close()
        return chunks

    def _clean_text(self, text: str) -> str:
        """Remove excessive whitespace and non-printable characters."""
        text = re.sub(r"\s+", " ", text)
        text = text.strip()
        return text

    def _split_text(self, text: str) -> List[str]:
        """
        Split *text* into chunks of at most `chunk_size` characters with
        `chunk_overlap` characters of overlap between consecutive chunks.
        Splitting prefers sentence / clause boundaries where possible.
        """
        if len(text) <= self.chunk_size:
            return [text]

        chunks: List[str] = []
        start = 0

        while start < len(text):
            end = start + self.chunk_size

            if end >= len(text):
                chunks.append(text[start:])
                break

            # try to break at a sentence boundary
            boundary = self._find_boundary(text, start, end)
            chunks.append(text[start:boundary].strip())
            next_start = boundary - self.chunk_overlap
            # Guarantee forward progress: if the boundary lands inside the
            # overlap window we would otherwise loop forever.
            if next_start <= start:
                next_start = boundary
            start = next_start

        return [c for c in chunks if c]

    @staticmethod
    def _find_boundary(text: str, start: int, end: int) -> int:
        """
        Walk backwards from *end* to find the nearest sentence-end ('.', '?', '!')
        or at least a space.  Falls back to *end* if none found in the window.
        """
        window = text[start:end]
        for sep in (". ", "? ", "! ", "\n", " "):
            pos = window.rfind(sep)
            if pos != -1:
                return start + pos + len(sep)
        return end