"""
ingest.py – Standalone script to pre-index PDFs.

Run this once (or whenever you add/change PDFs) to build the vector index
before starting the MCP server:

    python scripts/ingest.py

The script reads from pdfs/ and writes the Chroma index to data/chroma_db/.
"""

import logging
import sys
from pathlib import Path

# Allow imports from src/
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from ingestion import DocumentIngester
from vector_store import VectorStore

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s – %(message)s",
)
logger = logging.getLogger("ingest")

ROOT_DIR = Path(__file__).parent.parent
PDFS_DIR = ROOT_DIR / "pdfs"
DATA_DIR = ROOT_DIR / "data" / "chroma_db"


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    pdf_files = list(PDFS_DIR.glob("*.pdf"))
    if not pdf_files:
        logger.error("No PDF files found in '%s'. Add your PDFs and re-run.", PDFS_DIR)
        sys.exit(1)

    logger.info("Found %d PDF file(s) in '%s'.", len(pdf_files), PDFS_DIR)

    ingester = DocumentIngester(pdfs_dir=PDFS_DIR)
    vector_store = VectorStore(persist_directory=str(DATA_DIR))
    # Optional: clear existing index for a fresh rebuild
    if "--rebuild" in sys.argv:
        logger.info("--rebuild flag detected – clearing existing index.")
        vector_store.clear()

    chunks = ingester.ingest_all()
    if not chunks:
        logger.error("No text extracted from the PDFs. Check the files.")
        sys.exit(1)

    vector_store.add_documents(chunks)
    logger.info(
        "Ingestion complete. %d chunks indexed across %d document(s).",
        len(chunks),
        len(pdf_files),
    )
    logger.info("Documents in index: %s", vector_store.list_documents())


if __name__ == "__main__":
    main()
