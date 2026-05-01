"""
api/models.py
-------------
Pydantic request and response models for the DriveRAG API.
"""

from __future__ import annotations

from typing import Optional
from pydantic import BaseModel, Field


# ─── /sync-drive ─────────────────────────────────────────────────────────────

class SyncDriveRequest(BaseModel):
    """Optional overrides for the sync-drive endpoint."""
    folder_id: Optional[str] = Field(
        default=None,
        description="Google Drive folder ID to sync. Defaults to GDRIVE_FOLDER_ID env var.",
    )
    incremental: bool = Field(
        default=True,
        description="Only load files modified since the last sync.",
    )


class SyncDriveResponse(BaseModel):
    """Response returned after a drive sync."""
    status: str = Field(..., description="'ok' or 'error'")
    documents_loaded: int = Field(..., description="Number of documents fetched from Drive.")
    chunks_created: int = Field(..., description="Total number of text chunks created.")
    vectors_indexed: int = Field(..., description="Total vectors in the FAISS index after sync.")
    message: str = Field(default="", description="Human-readable summary.")


# ─── /ask ────────────────────────────────────────────────────────────────────

class AskRequest(BaseModel):
    """Request body for the /ask endpoint."""
    query: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="Natural language question to answer from your Google Drive documents.",
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Number of document chunks to retrieve for context.",
    )


class AskResponse(BaseModel):
    """Response returned from the /ask endpoint."""
    answer: str = Field(..., description="LLM-generated answer grounded in your documents.")
    sources: list[str] = Field(
        default_factory=list,
        description="File names of documents used to generate the answer.",
    )
    cached: bool = Field(
        default=False,
        description="True if this result was served from the query cache.",
    )
    chunks_used: int = Field(
        default=0,
        description="Number of retrieved chunks used as context.",
    )


# ─── /health ─────────────────────────────────────────────────────────────────

class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    vectors_indexed: int
    model: str
