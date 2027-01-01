
"""
DocuQuery MCP Server - Main Entry Point

Exposes document Q&A capabilities over the MCP protocol.
"""

from __future__ import annotations

import asyncio
import logging
import sys
from pathlib import Path

from dotenv import load_dotenv
from mcp.server import MCPServer

from ingestion import DocumentIngester
from vector_store import VectorStore
from qa_tool import QATool


# ── Paths and Environment ──────────────────────────────────────────────────────

ROOT_DIR = Path(__file__).resolve().parent.parent
PDFS_DIR = ROOT_DIR / "pdfs"
DATA_DIR = ROOT_DIR / "data" / "chroma_db"

load_dotenv(ROOT_DIR / ".env")


# ── Logging ────────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s – %(message)s",
    stream=sys.stderr,
)

logger = logging.getLogger("docuquery")


# ── Bootstrap ─────────────────────────────────────────────────────────────────

def build_system() -> QATool:
    """Ingest PDFs, initialize the vector store, and return the Q&A tool."""

    PDFS_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    ingester = DocumentIngester(pdfs_dir=PDFS_DIR)

    vector_store = VectorStore(
        persist_directory=str(DATA_DIR)
    )

    pdf_files = sorted(PDFS_DIR.glob("*.pdf"))

    if not pdf_files:
        logger.warning(
            "No PDF files found in %s. Add PDFs before querying.",
            PDFS_DIR,
        )
    else:
        logger.info("Found %d PDF(s). Starting ingestion...", len(pdf_files))

        chunks = ingester.ingest_all()
        vector_store.add_documents(chunks)

        logger.info(
            "Ingestion complete: %d chunks across %d PDF(s).",
            len(chunks),
            len(pdf_files),
        )

    return QATool(vector_store=vector_store)


# ── MCP Server ─────────────────────────────────────────────────────────────────

app = MCPServer("docuquery-mcp")

_qa: QATool | None = None


@app.tool()
async def query_documents(question: str, top_k: int = 5) -> str:
    """
    Ask a natural-language question about the ingested PDF documents.

    Returns a grounded answer with source attribution, including
    document names and page numbers.

    Args:
        question: The question to ask about the PDFs.
        top_k: Number of relevant document chunks to retrieve.
    """

    if _qa is None:
        raise RuntimeError("DocuQuery has not been initialized.")

    if not question.strip():
        raise ValueError("Question cannot be empty.")

    if isinstance(top_k, bool) or not isinstance(top_k, int):
        raise ValueError("top_k must be an integer.")

    if not 1 <= top_k <= 20:
        raise ValueError("top_k must be between 1 and 20.")

    return await asyncio.to_thread(
        _qa.answer,
        question.strip(),
        top_k=top_k,
    )


@app.tool()
def list_documents() -> str:
    """
    List all PDF documents ingested into the document store.
    """

    if _qa is None:
        raise RuntimeError("DocuQuery has not been initialized.")

    docs = _qa.list_documents()

    if not docs:
        return "No documents ingested yet."

    return (
        "**Ingested documents:**\n"
        + "\n".join(f"- {doc}" for doc in docs)
    )


# ── Entry Point ────────────────────────────────────────────────────────────────

def main() -> None:
    """Initialize DocuQuery and start the MCP stdio server."""

    global _qa

    logger.info("Starting DocuQuery MCP Server...")

    _qa = build_system()

    logger.info("Server ready. Waiting for MCP connections.")

    app.run(transport="stdio")


if __name__ == "__main__":
    main()
