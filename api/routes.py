"""
api/routes.py
-------------
FastAPI route handlers for:
  POST /sync-drive — Load Drive documents → chunk → embed → upsert to vector store
  POST /ask        — Embed query → retrieve chunks → call Groq LLM → return answer
  GET  /health     — Simple health check

Custom LLM call (no LangChain chains or wrappers):
  - Direct Groq SDK usage (OpenAI-compatible interface)
  - Custom system prompt with grounding instruction
  - Source extraction from chunk metadata
  - Query-level diskcache for repeated queries (exceptional feature)
"""

from __future__ import annotations

import hashlib
import logging
import os
from pathlib import Path
from typing import Optional

import diskcache
import groq
from dotenv import load_dotenv
from fastapi import APIRouter, HTTPException, status

from connectors.google_drive import DriveConnector
from embedding.embedder import EmbeddingService
from processing.chunker import DocumentChunker
from search.vector_store import VectorStore

from .models import (
    AskRequest,
    AskResponse,
    HealthResponse,
    SyncDriveRequest,
    SyncDriveResponse,
)

load_dotenv()

logger = logging.getLogger(__name__)

router = APIRouter()

# ─── Shared singletons (lazy-initialised at import) ──────────────────────────

_embedder: Optional[EmbeddingService] = None
_vector_store: Optional[VectorStore] = None
_cache: Optional[diskcache.Cache] = None

_STORE_DIR = Path(__file__).resolve().parent.parent / "store"
_CACHE_DIR = _STORE_DIR / "query_cache"
_CACHE_TTL = int(os.getenv("CACHE_TTL", "3600"))
_GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
_TOP_K = int(os.getenv("TOP_K", "5"))


def _get_embedder() -> EmbeddingService:
    global _embedder
    if _embedder is None:
        _embedder = EmbeddingService()
    return _embedder


def _get_vector_store() -> VectorStore:
    global _vector_store
    if _vector_store is None:
        _vector_store = VectorStore(dim=384)
    return _vector_store


def _get_cache() -> diskcache.Cache:
    global _cache
    if _cache is None:
        _CACHE_DIR.mkdir(parents=True, exist_ok=True)
        _cache = diskcache.Cache(str(_CACHE_DIR))
    return _cache


# ─── POST /sync-drive ────────────────────────────────────────────────────────

@router.post(
    "/sync-drive",
    response_model=SyncDriveResponse,
    status_code=status.HTTP_200_OK,
    summary="Sync Google Drive documents into the vector store",
    description=(
        "Loads documents from Google Drive, splits them into chunks, "
        "embeds each chunk, and upserts into the FAISS vector store. "
        "Supports incremental sync — only processes new or changed files."
    ),
)
async def sync_drive(request: SyncDriveRequest = SyncDriveRequest()) -> SyncDriveResponse:
    logger.info(
        "sync-drive triggered | folder_id=%s | incremental=%s",
        request.folder_id or "env default",
        request.incremental,
    )

    try:
        # 1. Load from Drive
        connector = DriveConnector(folder_id=request.folder_id)
        docs = connector.load(incremental=request.incremental)

        if not docs:
            vs = _get_vector_store()
            return SyncDriveResponse(
                status="ok",
                documents_loaded=0,
                chunks_created=0,
                vectors_indexed=vs.total_vectors(),
                message="No new or changed documents found. Index is up-to-date.",
            )

        # 2. Chunk
        chunker = DocumentChunker()
        chunks = chunker.chunk(docs)

        if not chunks:
            return SyncDriveResponse(
                status="ok",
                documents_loaded=len(docs),
                chunks_created=0,
                vectors_indexed=_get_vector_store().total_vectors(),
                message="Documents loaded but produced no chunks (possibly empty files).",
            )

        # 3. Embed
        embedder = _get_embedder()
        texts = [c.page_content for c in chunks]
        embeddings = embedder.embed_batch(texts)

        # 4. Build metadata list for SQLite
        metadata_list = [
            {
                "doc_id": c.metadata.get("doc_id", ""),
                "file_name": c.metadata.get("file_name", "unknown"),
                "chunk_index": c.metadata.get("chunk_index", idx),
                "chunk_text": c.page_content,
                "source": c.metadata.get("source", "gdrive"),
                "mime_type": c.metadata.get("mime_type", ""),
                "modified_at": c.metadata.get("modified_at", ""),
            }
            for idx, c in enumerate(chunks)
        ]

        # 5. Upsert into vector store
        vs = _get_vector_store()
        vs.upsert(embeddings, metadata_list)
        vs.save()

        # 6. Invalidate query cache (new docs = stale results)
        _get_cache().clear()
        logger.info("Query cache cleared after sync.")

        return SyncDriveResponse(
            status="ok",
            documents_loaded=len(docs),
            chunks_created=len(chunks),
            vectors_indexed=vs.total_vectors(),
            message=(
                f"Successfully indexed {len(docs)} document(s) "
                f"as {len(chunks)} chunks."
            ),
        )

    except ValueError as exc:
        logger.error("Configuration error during sync: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        )
    except Exception as exc:
        logger.exception("Unexpected error during sync-drive")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Sync failed: {exc}",
        )


# ─── POST /ask ───────────────────────────────────────────────────────────────

@router.post(
    "/ask",
    response_model=AskResponse,
    status_code=status.HTTP_200_OK,
    summary="Ask a question answered from your Google Drive documents",
    description=(
        "Embeds the query, retrieves the most relevant chunks from FAISS, "
        "builds a grounded context, and calls the OpenAI API directly (no LangChain). "
        "Results are cached by query hash for 1 hour."
    ),
)
async def ask(request: AskRequest) -> AskResponse:
    logger.info("ask endpoint | query='%s' | top_k=%d", request.query[:80], request.top_k)

    # ── Check query cache ────────────────────────────────────────────────────
    cache = _get_cache()
    cache_key = _make_cache_key(request.query, request.top_k)
    cached = cache.get(cache_key)
    if cached is not None:
        logger.info("Cache hit for query (key=%s)", cache_key[:12])
        return AskResponse(**{**cached, "cached": True})

    # ── Embed query ──────────────────────────────────────────────────────────
    try:
        embedder = _get_embedder()
        query_vec = embedder.embed_query(request.query)
    except Exception as exc:
        logger.error("Embedding failed: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Embedding failed: {exc}",
        )

    # ── Retrieve chunks ──────────────────────────────────────────────────────
    vs = _get_vector_store()
    chunks = vs.search(query_vec, top_k=request.top_k)

    if not chunks:
        no_data = AskResponse(
            answer="I don't know based on the provided documents. The index appears to be empty — please run /sync-drive first.",
            sources=[],
            cached=False,
            chunks_used=0,
        )
        return no_data

    # ── Build context ────────────────────────────────────────────────────────
    context = "\n\n".join(
        f"[Source: {c['file_name']}]\n{c['chunk_text']}" for c in chunks
    )
    sources = list(dict.fromkeys(c["file_name"] for c in chunks))  # preserve order, deduplicate

    # ── Call Groq directly (custom — no LangChain) ───────────────────────────
    try:
        answer = _call_groq(request.query, context)
    except groq.AuthenticationError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid Groq API key. Check GROQ_API_KEY in your .env file.",
        )
    except groq.RateLimitError:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Groq rate limit exceeded. Please try again shortly.",
        )
    except Exception as exc:
        logger.exception("OpenAI call failed")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"LLM call failed: {exc}",
        )

    # ── Cache & return ───────────────────────────────────────────────────────
    result = {
        "answer": answer,
        "sources": sources,
        "cached": False,
        "chunks_used": len(chunks),
    }
    cache.set(cache_key, result, expire=_CACHE_TTL)
    logger.info("Answer generated from %d chunks, sources: %s", len(chunks), sources)

    return AskResponse(**result)


# ─── GET /health ─────────────────────────────────────────────────────────────

@router.get(
    "/health",
    response_model=HealthResponse,
    status_code=status.HTTP_200_OK,
    summary="Health check",
)
async def health() -> HealthResponse:
    vs = _get_vector_store()
    return HealthResponse(
        status="ok",
        vectors_indexed=vs.total_vectors(),
        model=_GROQ_MODEL,
    )


# ─── Internal helpers ─────────────────────────────────────────────────────────

def _make_cache_key(query: str, top_k: int) -> str:
    """Create a deterministic cache key from the query and top_k."""
    raw = f"{query.strip().lower()}|{top_k}"
    return hashlib.md5(raw.encode()).hexdigest()


def _call_groq(query: str, context: str) -> str:
    """
    Call the Groq API directly using the official Groq SDK.
    Groq provides free, ultra-fast inference on open-source LLMs.
    No LangChain chains — direct prompt control.

    The system prompt instructs the model to answer ONLY from the provided
    context, preventing hallucination from the model's training data.
    """
    client = groq.Groq(api_key=os.getenv("GROQ_API_KEY"))

    response = client.chat.completions.create(
        model=_GROQ_MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a helpful assistant that answers questions exclusively "
                    "from the document context provided below. "
                    "Do NOT use any external knowledge. "
                    "If the answer cannot be found in the context, respond with: "
                    "'I don't know based on the provided documents.' "
                    "Always be concise and cite the source document name when relevant."
                ),
            },
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion: {query}",
            },
        ],
        max_tokens=500,
        temperature=0.2,
    )

    return response.choices[0].message.content.strip()
