"""
test_query.py – Quick CLI test harness.

Ask questions directly without spinning up the full MCP server:

    python scripts/test_query.py "What is the main topic of document X?"

Useful for verifying ingestion and answer quality before connecting an AI client.
"""

import logging
import sys
from pathlib import Path

# Allow imports from src/
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from dotenv import load_dotenv
load_dotenv(Path(__file__).parent.parent / ".env")

from vector_store import VectorStore
from qa_tool import QATool

logging.basicConfig(level=logging.WARNING)

ROOT_DIR = Path(__file__).parent.parent
DATA_DIR = ROOT_DIR / "data" / "chroma_db"


def main() -> None:
    if not DATA_DIR.exists():
        print("Vector store not found. Run 'python scripts/ingest.py' first.")
        sys.exit(1)

    vector_store = VectorStore(persist_directory=str(DATA_DIR))
    qa = QATool(vector_store=vector_store)

    docs = qa.list_documents()
    if not docs:
        print("No documents indexed. Run 'python scripts/ingest.py' first.")
        sys.exit(1)

    print(f"Indexed documents: {', '.join(docs)}\n")
    if len(sys.argv) > 1:
        question = " ".join(sys.argv[1:])
        print(f"Q: {question}\n")
        print(qa.answer(question))
    else:
        print("Interactive Q&A  (type 'exit' to quit)\n")
        while True:
            try:
                question = input("Q: ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if question.lower() in ("exit", "quit", "q"):
                break
            if not question:
                continue
            print()
            print(qa.answer(question))
            print()


if __name__ == "__main__":
    main()
