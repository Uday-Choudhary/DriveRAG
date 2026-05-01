# ✅ Task Breakdown — DriveRAG

## Phase 1 — Project Setup
- [x] Initialize Git repository with clean folder structure
- [x] Set up Python virtual environment
- [x] Create `requirements.txt` / `pyproject.toml`
- [x] Set up `.env` for secrets (Google credentials, OpenAI API key)
- [x] Write base `README.md` skeleton
- [x] Configure Docker + `docker-compose.yml` (bonus)

---

## Phase 2 — Google Drive Connector (`connectors/`)
> ✅ Use **LangChain `GoogleDriveLoader`** here — saves OAuth + export boilerplate

- [x] Create a Google Cloud project and enable Drive API
- [x] Set up OAuth 2.0 credentials and download `credentials.json`
- [x] Install and configure `langchain-community` + `google-api-python-client`
- [x] Implement `DriveConnector` class wrapping `GoogleDriveLoader`:
  - [x] Load PDFs, Google Docs, and TXT files from a target folder
  - [x] Extract `file_id`, `file_name`, `mime_type`, `modified_at` from loader metadata
  - [x] Save raw documents locally for processing
- [x] Implement `POST /sync-drive` API endpoint
- [x] Add incremental sync logic — track last-synced timestamps in a local JSON/SQLite state file *(strong candidate)*

```python
from langchain_community.document_loaders import GoogleDriveLoader

loader = GoogleDriveLoader(
    folder_id="your_folder_id",
    token_path="token.json",
    recursive=True,
)
docs = loader.load()  # Returns LangChain Document objects
```

---

## Phase 3 — Document Processing (`processing/`)
> ✅ Use **LangChain `RecursiveCharacterTextSplitter`** here — paragraph-aware, battle-tested

- [x] Receive loaded `Document` objects from the Drive connector
- [x] Apply text cleaning (strip extra whitespace, encoding issues)
- [x] Implement chunking using `RecursiveCharacterTextSplitter`:
  - [x] `chunk_size=400`, `chunk_overlap=50` (token-aware)
  - [x] Attach metadata per chunk: `doc_id`, `file_name`, `source=gdrive`, `chunk_index`

```python
from langchain.text_splitter import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=400,
    chunk_overlap=50,
    separators=["\n\n", "\n", ".", " "],
)
chunks = splitter.split_documents(docs)
```

---

## Phase 4 — Embedding Layer (`embedding/`)
> ✅ **Custom implementation** — no LangChain wrappers

- [x] Implement `EmbeddingService` class using `sentence-transformers`:
  - [x] Load `all-MiniLM-L6-v2` model
  - [x] `embed_batch(texts: list[str]) -> list[np.ndarray]`
  - [x] `embed_query(text: str) -> np.ndarray`
- [x] Use batch processing: `model.encode(texts, batch_size=64)`
- [x] Log embedding time for performance visibility

```python
from sentence_transformers import SentenceTransformer

class EmbeddingService:
    def __init__(self):
        self.model = SentenceTransformer("all-MiniLM-L6-v2")

    def embed_batch(self, texts):
        return self.model.encode(texts, batch_size=64, show_progress_bar=True)

    def embed_query(self, text):
        return self.model.encode([text])[0]
```

---

## Phase 5 — Storage & Search Layer (`search/`)
> ✅ **Custom implementation** — no LangChain wrappers

- [x] Implement `VectorStore` class using `faiss-cpu`:
  - [x] `upsert(chunks, embeddings, metadata_list)` — add to FAISS index + SQLite sidecar
  - [x] `search(query_embedding, top_k=5)` — return top chunks with metadata
  - [x] `delete_by_doc_id(doc_id)` — support re-sync of changed files
- [x] Persist FAISS index to disk: `faiss.write_index(index, "store/drive.index")`
- [x] Store `chunk_text`, `doc_id`, `file_name`, `chunk_index` in SQLite alongside FAISS
- [x] Add metadata filtering support *(exceptional)*

```python
import faiss
import numpy as np

class VectorStore:
    def __init__(self, dim=384):
        self.index = faiss.IndexFlatL2(dim)
        self.metadata = []  # parallel list to FAISS vectors

    def upsert(self, embeddings, metadata_list):
        self.index.add(np.array(embeddings))
        self.metadata.extend(metadata_list)

    def search(self, query_embedding, top_k=5):
        distances, indices = self.index.search(
            np.array([query_embedding]), top_k
        )
        return [self.metadata[i] for i in indices[0] if i != -1]
```

---

## Phase 6 — RAG Query System (`api/`)
> ✅ **Custom implementation** — direct OpenAI SDK call, no LangChain chains

- [x] Implement `POST /ask` endpoint:
  - [x] Accept `{ "query": "..." }`
  - [x] Embed the query using `EmbeddingService`
  - [x] Retrieve top-k chunks using `VectorStore.search()`
  - [x] Build context string from retrieved chunk texts
  - [x] Call OpenAI API directly with a custom prompt
  - [x] Extract source filenames from retrieved chunk metadata
  - [x] Return `{ "answer": "...", "sources": ["doc1.pdf", ...] }`
- [x] Add query-level caching (hash query → skip re-embedding on repeat) *(exceptional)*

```python
import openai

def generate_answer(query: str, context_chunks: list) -> dict:
    context = "\n\n".join([c["chunk_text"] for c in context_chunks])
    sources = list(set([c["file_name"] for c in context_chunks]))

    response = openai.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": (
                "Answer using ONLY the context below. "
                "If the answer isn't there, say 'I don't know based on the provided documents.'"
            )},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {query}"}
        ]
    )
    return {
        "answer": response.choices[0].message.content,
        "sources": sources
    }
```

---

## Phase 7 — API Finalization (`api/`)
- [x] Set up FastAPI app with proper routing
- [x] Add Pydantic request/response models
- [x] Add error handling (empty results, API failures, missing credentials)
- [x] Add structured logging throughout the pipeline
- [x] Verify Swagger docs work at `/docs`

---

## Phase 8 — Testing & Docs
- [x] Upload 2–3 sample documents (policy, SOP, FAQ)
- [x] Run 5+ test queries and capture outputs
- [x] Document sample Q&A pairs in `README.md`
- [x] Write architecture diagram in README
- [x] Final cleanup: remove hardcoded secrets, finalize `.gitignore`

---

## Folder Structure Target

```
driverag/
├── connectors/
│   └── google_drive.py       # LangChain GoogleDriveLoader wrapper
├── processing/
│   └── chunker.py            # LangChain RecursiveCharacterTextSplitter wrapper
├── embedding/
│   └── embedder.py           # Custom SentenceTransformers service
├── search/
│   └── vector_store.py       # Custom FAISS + SQLite store
├── api/
│   ├── main.py               # FastAPI app
│   └── routes.py             # /sync-drive and /ask endpoints
├── store/
│   └── drive.index           # Persisted FAISS index
├── .env.example
├── requirements.txt
├── docker-compose.yml
└── README.md
```

---

## Priority Order

| Priority | Task |
|---|---|
| 🔴 Must Have | Phases 1–6 (full pipeline working end-to-end) |
| 🟡 Strong | Incremental sync, good chunking config, clean API design |
| 🟢 Exceptional | Caching, metadata filtering, async pipeline, Docker |
