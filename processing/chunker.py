"""
processing/chunker.py
---------------------
Wraps LangChain's RecursiveCharacterTextSplitter to split documents into
semantic chunks with enriched metadata.

LangChain is used HERE because RecursiveCharacterTextSplitter is battle-tested
and paragraph-aware.  Everything else in the pipeline is a custom implementation.
"""

from __future__ import annotations

import logging
import re
from typing import Optional

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

logger = logging.getLogger(__name__)


class DocumentChunker:
    """
    Splits LangChain Documents into semantically coherent chunks.

    Parameters
    ----------
    chunk_size : int
        Maximum number of characters per chunk.
    chunk_overlap : int
        Number of characters to overlap between consecutive chunks.
    """

    def __init__(
        self,
        chunk_size: int = 400,
        chunk_overlap: int = 50,
    ) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ".", " ", ""],
        )

    # ─── Public API ───────────────────────────────────────────────────────────

    def chunk(self, docs: list[Document]) -> list[Document]:
        """
        Split a list of Documents into chunks with enriched metadata.

        Each returned Document has metadata:
            ``doc_id``, ``file_name``, ``source``, ``chunk_index``,
            ``mime_type``, ``modified_at``

        Parameters
        ----------
        docs : list[Document]
            Raw documents from DriveConnector.

        Returns
        -------
        list[Document]
            Chunked documents ready for embedding.
        """
        if not docs:
            logger.warning("chunk() received an empty document list")
            return []

        logger.info("Chunking %d documents ...", len(docs))

        # Clean documents before splitting
        cleaned_docs = [self._clean_doc(doc) for doc in docs]

        chunks = self._splitter.split_documents(cleaned_docs)

        # Enrich metadata with chunk_index per document
        doc_chunk_counters: dict[str, int] = {}
        enriched: list[Document] = []

        for chunk in chunks:
            doc_id = chunk.metadata.get("file_id", chunk.metadata.get("doc_id", ""))
            idx = doc_chunk_counters.get(doc_id, 0)
            doc_chunk_counters[doc_id] = idx + 1

            chunk.metadata.update(
                {
                    "doc_id": doc_id,
                    "chunk_index": idx,
                    # Preserve existing fields
                    "file_name": chunk.metadata.get("file_name", "unknown"),
                    "source": chunk.metadata.get("source", "gdrive"),
                    "mime_type": chunk.metadata.get("mime_type", ""),
                    "modified_at": chunk.metadata.get("modified_at", ""),
                }
            )
            enriched.append(chunk)

        logger.info(
            "Produced %d chunks from %d documents (avg %.1f chunks/doc)",
            len(enriched),
            len(docs),
            len(enriched) / max(len(docs), 1),
        )
        return enriched

    # ─── Helpers ──────────────────────────────────────────────────────────────

    @staticmethod
    def _clean_doc(doc: Document) -> Document:
        """
        Clean document text: normalise whitespace and strip control characters.
        Returns a new Document with cleaned content.
        """
        text = doc.page_content

        # Replace non-breaking spaces and zero-width chars
        text = text.replace("\u00a0", " ").replace("\u200b", "")

        # Collapse excessive blank lines (>2 consecutive newlines)
        text = re.sub(r"\n{3,}", "\n\n", text)

        # Strip leading/trailing whitespace per line
        text = "\n".join(line.rstrip() for line in text.splitlines())

        # Strip overall
        text = text.strip()

        return Document(page_content=text, metadata=doc.metadata.copy())
