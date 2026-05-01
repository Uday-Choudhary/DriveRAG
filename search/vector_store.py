"""
search/vector_store.py
----------------------
Custom FAISS-based vector store with an SQLite metadata sidecar.

Why custom (not LangChain's FAISS wrapper)?
  - Transparent behaviour — no hidden retry or normalisation logic
  - Full control over metadata schema and persistence format
  - Supports delete_by_doc_id for incremental re-sync
  - Easy to swap FAISS index type (Flat → IVF → HNSW) without refactoring

Storage layout
--------------
store/
  drive.index     — FAISS flat L2 index serialised to disk
  metadata.db     — SQLite database; rows keyed by FAISS row-id (faiss_id)
"""

from __future__ import annotations

import logging
import sqlite3
from pathlib import Path
from typing import Optional

import faiss
import numpy as np

logger = logging.getLogger(__name__)

_STORE_DIR = Path(__file__).resolve().parent.parent / "store"
_INDEX_PATH = _STORE_DIR / "drive.index"
_DB_PATH = _STORE_DIR / "metadata.db"

_CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS chunks (
    faiss_id    INTEGER PRIMARY KEY,
    doc_id      TEXT    NOT NULL,
    file_name   TEXT    NOT NULL,
    chunk_index INTEGER NOT NULL,
    chunk_text  TEXT    NOT NULL,
    source      TEXT    DEFAULT 'gdrive',
    mime_type   TEXT    DEFAULT '',
    modified_at TEXT    DEFAULT ''
);
"""

_CREATE_DOCID_IDX_SQL = """
CREATE INDEX IF NOT EXISTS idx_doc_id ON chunks (doc_id);
"""


class VectorStore:
    """
    Custom FAISS + SQLite vector store.

    Operations
    ----------
    upsert      — Add embeddings to FAISS + metadata rows to SQLite.
    search      — Find top-k similar chunks for a query embedding.
    delete_by_doc_id — Remove all chunks for a document (for re-sync).
    save / load — Persist / restore the FAISS index.

    Parameters
    ----------
    dim : int
        Embedding dimensionality (must match EmbeddingService.dim).
    index_path : Path | str
        Where the FAISS index file is stored.
    db_path : Path | str
        Where the SQLite metadata database is stored.
    """

    def __init__(
        self,
        dim: int = 384,
        index_path: Optional[Path | str] = None,
        db_path: Optional[Path | str] = None,
    ) -> None:
        self.dim = dim
        self.index_path = Path(index_path or _INDEX_PATH)
        self.db_path = Path(db_path or _DB_PATH)

        # Ensure store directory exists
        self.index_path.parent.mkdir(parents=True, exist_ok=True)

        # Initialise or load FAISS index
        if self.index_path.exists():
            self.index = faiss.read_index(str(self.index_path))
            logger.info(
                "Loaded existing FAISS index from %s (%d vectors)",
                self.index_path,
                self.index.ntotal,
            )
        else:
            self.index = faiss.IndexFlatL2(dim)
            logger.info("Created new FAISS IndexFlatL2 (dim=%d)", dim)

        # Initialise SQLite
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_db()

    # ─── Setup ────────────────────────────────────────────────────────────────

    def _init_db(self) -> None:
        """Create the chunks table if it doesn't exist."""
        with self._conn:
            self._conn.execute(_CREATE_TABLE_SQL)
            self._conn.execute(_CREATE_DOCID_IDX_SQL)
        logger.debug("SQLite metadata DB initialised at %s", self.db_path)

    # ─── Public API ───────────────────────────────────────────────────────────

    def upsert(
        self,
        embeddings: np.ndarray,
        metadata_list: list[dict],
    ) -> None:
        """
        Add embeddings to the FAISS index and metadata to SQLite.

        The FAISS row-id for each vector is the current ``index.ntotal``
        before addition, so we assign sequential IDs and mirror them in SQLite.

        Parameters
        ----------
        embeddings : np.ndarray
            Shape ``(n, dim)`` float32 array.
        metadata_list : list[dict]
            Parallel list of metadata dicts (one per embedding).
            Each dict must contain: ``doc_id``, ``file_name``, ``chunk_index``,
            ``chunk_text``.  Optional: ``source``, ``mime_type``, ``modified_at``.
        """
        if len(embeddings) == 0:
            logger.warning("upsert() called with 0 embeddings — nothing to do.")
            return

        assert len(embeddings) == len(metadata_list), (
            "embeddings and metadata_list must have the same length"
        )

        # Assign FAISS IDs (sequential from current total)
        start_id = self.index.ntotal
        faiss_ids = list(range(start_id, start_id + len(embeddings)))

        # Add to FAISS index
        self.index.add(np.array(embeddings, dtype=np.float32))
        logger.info(
            "Added %d vectors to FAISS (total now: %d)",
            len(embeddings),
            self.index.ntotal,
        )

        # Insert metadata rows into SQLite
        rows = [
            (
                faiss_id,
                meta.get("doc_id", ""),
                meta.get("file_name", "unknown"),
                meta.get("chunk_index", idx),
                meta.get("chunk_text", ""),
                meta.get("source", "gdrive"),
                meta.get("mime_type", ""),
                meta.get("modified_at", ""),
            )
            for idx, (faiss_id, meta) in enumerate(zip(faiss_ids, metadata_list))
        ]

        with self._conn:
            self._conn.executemany(
                """INSERT OR REPLACE INTO chunks
                   (faiss_id, doc_id, file_name, chunk_index, chunk_text,
                    source, mime_type, modified_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                rows,
            )
        logger.debug("Inserted %d metadata rows into SQLite", len(rows))

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        doc_id_filter: Optional[str] = None,
    ) -> list[dict]:
        """
        Find the top-k most similar chunks for a query embedding.

        Parameters
        ----------
        query_embedding : np.ndarray
            Shape ``(dim,)`` float32 vector.
        top_k : int
            Number of results to return.
        doc_id_filter : str | None
            If set, only return results from this specific document.

        Returns
        -------
        list[dict]
            List of metadata dicts with an added ``score`` (L2 distance).
        """
        if self.index.ntotal == 0:
            logger.warning("search() called on an empty index — returning []")
            return []

        query = np.array([query_embedding], dtype=np.float32)
        distances, indices = self.index.search(query, top_k)

        faiss_ids = [int(i) for i in indices[0] if i != -1]
        dist_map = {
            int(i): float(d)
            for i, d in zip(indices[0], distances[0])
            if i != -1
        }

        if not faiss_ids:
            return []

        placeholders = ",".join("?" * len(faiss_ids))
        sql = f"SELECT * FROM chunks WHERE faiss_id IN ({placeholders})"
        params: list = faiss_ids

        if doc_id_filter:
            sql += " AND doc_id = ?"
            params.append(doc_id_filter)

        cursor = self._conn.execute(sql, params)
        rows = cursor.fetchall()

        results = []
        for row in rows:
            meta = dict(row)
            meta["score"] = dist_map.get(meta["faiss_id"], float("inf"))
            results.append(meta)

        # Sort by ascending L2 distance (smaller = more similar)
        results.sort(key=lambda x: x["score"])
        return results

    def delete_by_doc_id(self, doc_id: str) -> int:
        """
        Remove all chunks for a given document from SQLite.

        Note: FAISS does not support deletion natively (IndexFlatL2).
        Deleted vectors remain in the FAISS index but are skipped because
        their SQLite rows are gone.  Call ``rebuild()`` periodically to
        compact the index.

        Returns
        -------
        int
            Number of rows deleted.
        """
        cursor = self._conn.execute(
            "DELETE FROM chunks WHERE doc_id = ?", (doc_id,)
        )
        self._conn.commit()
        n = cursor.rowcount
        logger.info("Deleted %d chunks for doc_id=%s", n, doc_id)
        return n

    def save(self) -> None:
        """Persist the FAISS index to disk."""
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(self.index_path))
        logger.info(
            "FAISS index saved to %s (%d vectors)", self.index_path, self.index.ntotal
        )

    def load(self) -> None:
        """Load the FAISS index from disk."""
        if not self.index_path.exists():
            raise FileNotFoundError(
                f"No FAISS index found at {self.index_path}. "
                "Run /sync-drive first."
            )
        self.index = faiss.read_index(str(self.index_path))
        logger.info(
            "FAISS index loaded from %s (%d vectors)",
            self.index_path,
            self.index.ntotal,
        )

    def total_vectors(self) -> int:
        """Return the number of vectors currently in the index."""
        return self.index.ntotal

    def close(self) -> None:
        """Close the SQLite connection."""
        self._conn.close()
