
"""
qa_tool.py – Retrieval-Augmented Generation (RAG) Q&A layer.

1. Retrieves the top-k relevant chunks from the vector store.
2. Builds a prompt that includes those chunks as grounded context.
3. Calls the Gemini API to synthesise a final answer.
4. Returns the answer with source attribution.
"""

from __future__ import annotations

import logging
import os
import re
from typing import List, Dict, Any

from google import genai

from vector_store import VectorStore

logger = logging.getLogger("docuquery.qa")


# ── Constants ──────────────────────────────────────────────────────────────────

MODEL = "gemini-3.5-flash-lite"

NO_DOCS_MSG = (
    "No documents have been ingested yet. "
    "Please add PDF files to the `pdfs/` directory and restart the server."
)

NO_RESULTS_MSG = (
    "I could not find relevant content in the ingested documents to answer that question. "
    "Please try rephrasing or ask about a topic covered in the provided PDFs."
)

SYSTEM_PROMPT = """You are a precise document Q&A assistant.

You will be given excerpts from one or more PDF documents together with a question.

Your tasks:
1. Answer the question accurately using ONLY the provided context.
2. If the answer requires information from multiple documents, synthesise it clearly.
3. Use numbered source references such as [1] when supporting factual claims.
4. Do not generate a separate Sources section. The application will append the source list automatically.
5. If the context does not contain enough information, say so honestly.
6. Do not hallucinate.
7. Keep answers concise but complete.
"""


class QATool:
    """
    High-level Q&A interface.

    Wraps retrieval (VectorStore) and generation (Gemini API)
    into a single answer(question) call.
    """

    def __init__(self, vector_store: VectorStore) -> None:
        self._vs = vector_store

        api_key = os.getenv("GEMINI_API_KEY")

        if not api_key:
            raise EnvironmentError(
                "GEMINI_API_KEY environment variable is not set. "
                "Add it to your .env file before starting the server."
            )

        self._client = genai.Client(api_key=api_key)

    # ── Public API ──────────────────────────────────────────────────────────────

    def answer(self, question: str, top_k: int = 5) -> str:
        """
        Retrieve relevant chunks then generate a grounded answer.

        Returns a Markdown-formatted string containing:
        - Answer
        - Source attribution
        """

        docs = self._vs.list_documents()

        if not docs:
            return NO_DOCS_MSG

        hits = self._vs.query(question, top_k=top_k)

        if not hits:
            return NO_RESULTS_MSG

        context_block = self._build_context(hits)
        prompt = self._build_prompt(question, context_block)

        logger.info("Calling Gemini for question: '%s...'", question[:60])

        response = self._client.models.generate_content(
            model=MODEL,
            contents=f"{SYSTEM_PROMPT}\n\n{prompt}"
        )

        answer_text = (response.text or "").strip()

        if not answer_text:
            raise RuntimeError("Gemini returned an empty response.")

        sources = self._format_sources(hits, answer_text)

        return f"{answer_text}\n\n---\n**Sources:**\n{sources}"

    def list_documents(self) -> List[str]:
        """Return names of all ingested documents."""
        return self._vs.list_documents()

    # ── Private Helpers ─────────────────────────────────────────────────────────

    def _build_context(self, hits: List[Dict[str, Any]]) -> str:
        """Render retrieved chunks into a numbered context block."""

        parts = []

        for i, hit in enumerate(hits, 1):
            parts.append(
                f"[{i}] Source: {hit['source_ref']}\n"
                f"{hit['text']}"
            )

        return "\n\n".join(parts)

    def _build_prompt(self, question: str, context: str) -> str:
        """Build the prompt using the retrieved context and question."""

        return (
            f"## Context\n\n{context}\n\n"
            f"## Question\n\n{question}"
        )

    def _format_sources(
        self,
        hits: List[Dict[str, Any]],
        answer_text: str
    ) -> str:
        """Format only the sources explicitly cited in the answer."""

        cited_indices = {
            int(index)
            for index in re.findall(r"\[(\d+)\]", answer_text)
        }

        seen = set()
        lines = []

        for index, hit in enumerate(hits, start=1):
            if index not in cited_indices:
                continue

            ref = hit["source_ref"]

            if ref not in seen:
                seen.add(ref)
                lines.append(f"- {ref}")

        if not lines:
            return "- No specific source was cited."

        return "\n".join(lines)