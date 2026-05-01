"""
api/main.py
-----------
FastAPI application entry point for DriveRAG.

Run locally:
    uvicorn api.main:app --reload --port 8000

Swagger docs:
    http://localhost:8000/docs
"""

from __future__ import annotations

import logging
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

load_dotenv()

# ─── Logging ──────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


# ─── Lifespan ─────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifespan handler.
    On startup: pre-warm the embedding model and load the FAISS index if it exists.
    On shutdown: flush the SQLite connection.
    """
    from embedding.embedder import EmbeddingService
    from search.vector_store import VectorStore

    logger.info("DriveRAG API starting up ...")

    # Pre-warm embedding model (avoids cold-start latency on first /ask)
    try:
        _embedder = EmbeddingService()
        app.state.embedder = _embedder
        logger.info("Embedding model pre-loaded (dim=%d)", _embedder.dim)
    except Exception as exc:
        logger.warning("Could not pre-load embedding model: %s", exc)

    # Load existing FAISS index if available
    try:
        vs = VectorStore(dim=384)
        app.state.vector_store = vs
        logger.info(
            "Vector store ready | %d vectors indexed", vs.total_vectors()
        )
    except Exception as exc:
        logger.warning("Vector store init warning: %s", exc)

    yield

    # Shutdown
    logger.info("DriveRAG API shutting down ...")
    if hasattr(app.state, "vector_store"):
        app.state.vector_store.close()


# ─── App ──────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="DriveRAG API",
    description=(
        "An intelligent document Q&A system that connects to your Google Drive, "
        "ingests PDFs, Docs, and TXT files, and answers natural language questions "
        "with source citations — powered by custom FAISS + SentenceTransformers + OpenAI."
    ),
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS — allow all origins in dev; restrict in production
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── Routes ───────────────────────────────────────────────────────────────────

from api.routes import router  # noqa: E402

app.include_router(router, prefix="", tags=["DriveRAG"])


# ─── Global exception handler ─────────────────────────────────────────────────

@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    logger.exception("Unhandled exception: %s", exc)
    return JSONResponse(
        status_code=500,
        content={"detail": "An unexpected error occurred. Check server logs."},
    )


# ─── Root ─────────────────────────────────────────────────────────────────────

@app.get("/", include_in_schema=False)
async def root():
    return {
        "service": "DriveRAG",
        "version": "1.0.0",
        "docs": "/docs",
        "endpoints": ["/sync-drive", "/ask", "/health"],
    }
