"""
vector_store.py – Chroma-backed vector store.

Embeds DocumentChunks with sentence-transformers and persists the collection
to disk so re-indexing is only needed when documents change.
"""

from __future__ import annotations

import hashlib
import logging
from typing import List, Dict, Any

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

from ingestion import DocumentChunk

logger = logging.getLogger("docuquery.vector_store")

COLLECTION_NAME  = "docuquery_documents"
EMBEDDING_MODEL  = "all-MiniLM-L6-v2"   # fast, good quality, runs offline


class VectorStore:
    """
    Thin wrapper around ChromaDB.

    • Embeds text with a local sentence-transformer model (no API key needed).
    • Persists the collection to *persist_directory* so the index survives
      restarts.
    • Skips chunks that are already indexed (idempotent add).
    """

    def __init__(self, persist_directory: str) -> None:
        logger.info("Loading embedding model '%s'…", EMBEDDING_MODEL)
        self._embedder = SentenceTransformer(EMBEDDING_MODEL)

        self._client = chromadb.PersistentClient(
            path=persist_directory,
            settings=Settings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info(
            "Vector store ready – collection '%s' has %d documents.",
            COLLECTION_NAME,
            self._collection.count(),
        )

    # ── Indexing ────────────────────────────────────────────────────────────────

    def add_documents(self, chunks: List[DocumentChunk]) -> None:
        """Embed and store *chunks*.  Already-indexed chunks are skipped."""
        if not chunks:
            return

        ids       = [self._chunk_id(c) for c in chunks]
        existing  = set(self._collection.get(ids=ids)["ids"])
        new_chunks = [c for c, cid in zip(chunks, ids) if cid not in existing]

        if not new_chunks:
            logger.info("All %d chunks already indexed – skipping.", len(chunks))
            return

        logger.info("Embedding %d new chunk(s)…", len(new_chunks))
        texts      = [c.text for c in new_chunks]
        embeddings = self._embedder.encode(texts, show_progress_bar=False).tolist()
        metadatas  = [
            {
                "doc_name":    c.doc_name,
                "page_number": c.page_number,
                "chunk_index": c.chunk_index,
                "total_pages": c.total_pages,
                "source_ref":  c.source_ref,
            }
            for c in new_chunks
        ]
        new_ids = [self._chunk_id(c) for c in new_chunks]

        self._collection.add(
            ids        = new_ids,
            embeddings = embeddings,
            documents  = texts,
            metadatas  = metadatas,
        )
        logger.info("Indexed %d new chunk(s). Total: %d.", len(new_chunks), self._collection.count())

    # ── Retrieval ───────────────────────────────────────────────────────────────

    def query(self, question: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Return the *top_k* most relevant chunks for *question*.

        Each result dict contains:
            text, doc_name, page_number, source_ref, distance
        """
        if self._collection.count() == 0:
            return []

        query_embedding = self._embedder.encode([question], show_progress_bar=False).tolist()
        results = self._collection.query(
            query_embeddings = query_embedding,
            n_results        = min(top_k, self._collection.count()),
            include          = ["documents", "metadatas", "distances"],
        )

        hits = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            hits.append(
                {
                    "text":        doc,
                    "doc_name":    meta.get("doc_name", "unknown"),
                    "page_number": meta.get("page_number", 0),
                    "source_ref":  meta.get("source_ref", ""),
                    "distance":    round(float(dist), 4),
                }
            )

        return hits

    # ── Utility ─────────────────────────────────────────────────────────────────

    def list_documents(self) -> List[str]:
        """Return unique document names currently stored."""
        if self._collection.count() == 0:
            return []
        all_meta = self._collection.get(include=["metadatas"])["metadatas"]
        return sorted({m.get("doc_name", "") for m in all_meta if m.get("doc_name")})

    def clear(self) -> None:
        """Delete all documents from the collection."""
        self._client.delete_collection(COLLECTION_NAME)
        self._collection = self._client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info("Collection cleared.")

    # ── Internal ────────────────────────────────────────────────────────────────

    @staticmethod
    def _chunk_id(chunk: DocumentChunk) -> str:
        """Stable, deterministic ID for a chunk based on its content."""
        key = f"{chunk.doc_name}|{chunk.page_number}|{chunk.chunk_index}|{chunk.text[:80]}"
        return hashlib.md5(key.encode()).hexdigest()