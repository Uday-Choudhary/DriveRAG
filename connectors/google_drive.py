"""
connectors/google_drive.py
--------------------------
Wraps LangChain's GoogleDriveLoader to load documents from a Google Drive folder.
Implements incremental sync: only loads files modified since the last sync.

LangChain is used HERE (and only here) because it saves ~150 lines of OAuth +
Drive API boilerplate.  All downstream stages (embedding, vector store, LLM call)
are custom implementations.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from langchain_google_community import GoogleDriveLoader
from langchain_core.documents import Document

load_dotenv()

logger = logging.getLogger(__name__)

# ─── State file location ──────────────────────────────────────────────────────
_STORE_DIR = Path(__file__).resolve().parent.parent / "store"
_SYNC_STATE_FILE = _STORE_DIR / "sync_state.json"


def _load_sync_state() -> dict:
    """Return the persisted sync state dict, or an empty dict if none exists."""
    if _SYNC_STATE_FILE.exists():
        with open(_SYNC_STATE_FILE, "r") as f:
            return json.load(f)
    return {}


def _save_sync_state(state: dict) -> None:
    """Persist the sync state to disk."""
    _STORE_DIR.mkdir(parents=True, exist_ok=True)
    with open(_SYNC_STATE_FILE, "w") as f:
        json.dump(state, f, indent=2)


class DriveConnector:
    """
    Loads documents from a Google Drive folder using LangChain's GoogleDriveLoader.

    Attributes
    ----------
    folder_id : str
        The Google Drive folder ID to index.
    credentials_path : str
        Path to the OAuth 2.0 credentials JSON file.
    token_path : str
        Path where the authorised token will be stored.
    """

    def __init__(
        self,
        folder_id: Optional[str] = None,
        credentials_path: Optional[str] = None,
        token_path: Optional[str] = None,
    ) -> None:
        self.folder_id = folder_id or os.getenv("GDRIVE_FOLDER_ID", "")
        self.credentials_path = credentials_path or os.getenv(
            "GOOGLE_CREDENTIALS_PATH", "credentials.json"
        )
        self.token_path = token_path or os.getenv(
            "GOOGLE_TOKEN_PATH", "token.json"
        )

        if not self.folder_id:
            raise ValueError(
                "Google Drive folder_id is required. "
                "Set GDRIVE_FOLDER_ID in your .env file."
            )

    # ─── Public API ───────────────────────────────────────────────────────────

    def load(self, incremental: bool = True) -> list[Document]:
        """
        Load documents from Google Drive.

        Parameters
        ----------
        incremental : bool
            If True, only return documents that have changed since the last sync.

        Returns
        -------
        list[Document]
            LangChain Document objects ready for chunking.  Each Document's
            metadata dict contains: ``file_id``, ``file_name``, ``mime_type``,
            ``modified_at`` (ISO-8601 string), ``source``.
        """
        logger.info(
            "Starting Google Drive load | folder=%s | incremental=%s",
            self.folder_id,
            incremental,
        )

        # Workaround for LangChain's GoogleDriveLoader logic:
        # It only triggers the local OAuth browser flow if GOOGLE_APPLICATION_CREDENTIALS
        # is present in os.environ. Otherwise, it tries to use application default credentials.
        if "GOOGLE_APPLICATION_CREDENTIALS" not in os.environ:
            os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = self.credentials_path

        loader = GoogleDriveLoader(
            folder_id=self.folder_id,
            credentials_path=self.credentials_path,
            token_path=self.token_path,
            recursive=True,
            file_types=["document", "pdf"],
            # drive.readonly: read any file in Drive (not just app-created ones)
            scopes=["https://www.googleapis.com/auth/drive.readonly"],
        )

        try:
            raw_docs: list[Document] = loader.load()
        except Exception as exc:
            logger.error("GoogleDriveLoader failed: %s", exc)
            raise

        logger.info("Loaded %d raw documents from Drive", len(raw_docs))

        # Normalise metadata ──────────────────────────────────────────────────
        normalised: list[Document] = []
        for doc in raw_docs:
            meta = doc.metadata or {}
            doc.metadata = {
                "file_id": meta.get("id", meta.get("file_id", "")),
                "file_name": meta.get("title", meta.get("file_name", "unknown")),
                "mime_type": meta.get("mime_type", ""),
                "modified_at": meta.get("modifiedTime", meta.get("modified_at", "")),
                "source": "gdrive",
            }
            normalised.append(doc)

        if not incremental:
            self._update_sync_state(normalised)
            return normalised

        # Incremental filter ──────────────────────────────────────────────────
        sync_state = _load_sync_state()
        new_or_changed: list[Document] = []

        for doc in normalised:
            file_id = doc.metadata["file_id"]
            modified_at = doc.metadata["modified_at"]

            last_synced = sync_state.get(file_id)
            if last_synced is None or modified_at > last_synced:
                new_or_changed.append(doc)
                logger.debug(
                    "Queuing for re-index: %s (modified_at=%s, last_synced=%s)",
                    doc.metadata["file_name"],
                    modified_at,
                    last_synced,
                )

        logger.info(
            "Incremental sync: %d / %d documents are new or changed",
            len(new_or_changed),
            len(normalised),
        )

        self._update_sync_state(normalised)
        return new_or_changed

    # ─── Helpers ──────────────────────────────────────────────────────────────

    def _update_sync_state(self, docs: list[Document]) -> None:
        """Persist the current modified_at timestamps to the sync state file."""
        state = _load_sync_state()
        now_iso = datetime.now(timezone.utc).isoformat()

        for doc in docs:
            file_id = doc.metadata.get("file_id", "")
            if file_id:
                state[file_id] = doc.metadata.get("modified_at") or now_iso

        _save_sync_state(state)
        logger.debug("Sync state updated for %d files", len(docs))
