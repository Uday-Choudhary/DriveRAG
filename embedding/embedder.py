"""
embedding/embedder.py
---------------------
Custom embedding service using sentence-transformers.
No LangChain wrappers — direct model access for full control over batching,
model selection, and performance visibility.

Model: all-MiniLM-L6-v2
  - 384-dimensional vectors
  - Fast on CPU
  - Free, no API key required
"""

from __future__ import annotations

import logging
import time
from typing import Optional

import numpy as np
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

_DEFAULT_MODEL = "all-MiniLM-L6-v2"
_DEFAULT_BATCH_SIZE = 2  # Extremely small batch size to fit in 512MB RAM


class EmbeddingService:
    """
    Wraps a SentenceTransformer model to produce embeddings for both
    document chunks (batch) and user queries (single).

    This is a custom implementation — not a LangChain wrapper — so we have
    full control over model swapping, batching strategy, and progress logging.

    Parameters
    ----------
    model_name : str
        HuggingFace model name.  Defaults to ``all-MiniLM-L6-v2``.
    batch_size : int
        Number of texts to embed per forward pass.
    """

    def __init__(
        self,
        model_name: str = _DEFAULT_MODEL,
        batch_size: int = _DEFAULT_BATCH_SIZE,
    ) -> None:
        self.model_name = model_name
        self.batch_size = batch_size

        import gc
        import torch
        torch.set_num_threads(1)
        gc.collect()

        logger.info("Loading embedding model: %s", model_name)
        t0 = time.perf_counter()
        self._model = SentenceTransformer(model_name)
        
        # Free memory immediately after model load
        gc.collect()
        
        # get_embedding_dimension() is the new name in sentence-transformers v5+
        self.dim: int = (
            self._model.get_embedding_dimension()
            if hasattr(self._model, "get_embedding_dimension")
            else self._model.get_sentence_embedding_dimension()
        )  # 384
        logger.info(
            "Embedding model loaded in %.2fs | dim=%d",
            time.perf_counter() - t0,
            self.dim,
        )

    # ─── Public API ───────────────────────────────────────────────────────────

    def embed_batch(self, texts: list[str]) -> np.ndarray:
        """
        Embed a list of texts in batches.

        Parameters
        ----------
        texts : list[str]
            Texts to embed (document chunks).

        Returns
        -------
        np.ndarray
            Shape ``(len(texts), dim)`` — one vector per input text.
        """
        if not texts:
            return np.empty((0, self.dim), dtype=np.float32)

        logger.info(
            "Embedding batch of %d texts (batch_size=%d) ...",
            len(texts),
            self.batch_size,
        )
        t0 = time.perf_counter()

        import gc
        gc.collect()

        embeddings: np.ndarray = self._model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=len(texts) > 100,
            convert_to_numpy=True,
        )

        gc.collect()

        elapsed = time.perf_counter() - t0
        logger.info(
            "Batch embedding done | %d vectors | %.2fs | %.1f texts/s",
            len(texts),
            elapsed,
            len(texts) / max(elapsed, 1e-6),
        )
        return embeddings.astype(np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        """
        Embed a single query string.

        Parameters
        ----------
        text : str
            The user's natural language query.

        Returns
        -------
        np.ndarray
            Shape ``(dim,)`` — a single embedding vector.
        """
        if not text or not text.strip():
            raise ValueError("Query text must not be empty.")

        t0 = time.perf_counter()
        vec: np.ndarray = self._model.encode(
            [text],
            convert_to_numpy=True,
        )[0]
        logger.debug(
            "Query embedded in %.3fs", time.perf_counter() - t0
        )
        return vec.astype(np.float32)
