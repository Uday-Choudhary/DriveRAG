# 🛠️ Tech Stack — DriveRAG

## Hybrid Strategy

> Use LangChain **only** for Google Drive loading and text splitting.
> Write embedding, vector storage, and LLM calls **yourself**.

This gives you the time-saving benefits of LangChain's mature connectors while demonstrating raw RAG understanding where evaluators are actually looking.

---

## Summary Table

| Layer | Technology | LangChain? | Reason |
|---|---|---|---|
| Language | Python 3.11+ | — | Ecosystem fit for ML/AI pipelines |
| API Framework | FastAPI | — | Async, auto Swagger docs, Pydantic |
| Drive Loading | `GoogleDriveLoader` | ✅ Yes | Saves OAuth + export boilerplate |
| Text Splitting | `RecursiveCharacterTextSplitter` | ✅ Yes | Battle-tested, paragraph-aware |
| Embedding | `sentence-transformers` | ❌ Custom | Full control, free, runs locally |
| Vector Store | FAISS + SQLite | ❌ Custom | No abstraction, easy to debug |
| LLM Call | OpenAI SDK (direct) | ❌ Custom | Direct prompt + source control |
| Caching | `diskcache` | ❌ Custom | Simple query-level cache |
| Env Management | `python-dotenv` | — | Clean secrets handling |
| Containerization | Docker + Docker Compose | — | Reproducible environment (bonus) |

---

## Layer-by-Layer Breakdown

### 1. ✅ LangChain — Google Drive Loader (`connectors/`)

**Library**: `langchain-community`, `google-api-python-client`, `google-auth-oauthlib`

Use `GoogleDriveLoader` to handle OAuth token flow, Drive API calls, and file export — this would be ~150 lines of boilerplate otherwise.

```python
from langchain_community.document_loaders import GoogleDriveLoader

loader = GoogleDriveLoader(
    folder_id="your_folder_id",
    token_path="token.json",
    recursive=True,
    file_types=["document", "pdf", "plain text"],
)
docs = loader.load()
# Each doc has: page_content (str) + metadata (source, title, id)
```

**What you get back**: LangChain `Document` objects with `page_content` and `metadata` — pass these directly to the splitter.

---

### 2. ✅ LangChain — Text Splitter (`processing/`)

**Library**: `langchain` (core)

`RecursiveCharacterTextSplitter` splits on paragraphs first, then sentences, then words — much smarter than naive fixed-size slicing.

```python
from langchain.text_splitter import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=400,
    chunk_overlap=50,
    separators=["\n\n", "\n", ".", " "],
)
chunks = splitter.split_documents(docs)
# Each chunk: Document(page_content=..., metadata={source, title, ...})
```

After splitting, enrich metadata with `chunk_index` before passing to embedder.

---

### 3. ❌ Custom — Embedding Service (`embedding/`)

**Library**: `sentence-transformers`
**Model**: `all-MiniLM-L6-v2` — 384-dim vectors, fast on CPU, free

```python
from sentence_transformers import SentenceTransformer
import numpy as np

class EmbeddingService:
    def __init__(self):
        self.model = SentenceTransformer("all-MiniLM-L6-v2")

    def embed_batch(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(texts, batch_size=64, show_progress_bar=True)

    def embed_query(self, text: str) -> np.ndarray:
        return self.model.encode([text])[0]
```

Why custom: full control over batching, model swapping, and no hidden retry/caching logic.

---

### 4. ❌ Custom — Vector Store (`search/`)

**Library**: `faiss-cpu` for similarity search + `sqlite3` (stdlib) for metadata

```python
import faiss
import numpy as np
import sqlite3

class VectorStore:
    def __init__(self, dim=384, index_path="store/drive.index"):
        self.index = faiss.IndexFlatL2(dim)
        self.index_path = index_path
        self._init_db()

    def upsert(self, embeddings: np.ndarray, metadata_list: list[dict]):
        self.index.add(embeddings)
        # Save metadata to SQLite with rowid matching FAISS position
        ...

    def search(self, query_embedding: np.ndarray, top_k=5) -> list[dict]:
        distances, indices = self.index.search(
            np.array([query_embedding]), top_k
        )
        return self._fetch_metadata(indices[0])

    def save(self):
        faiss.write_index(self.index, self.index_path)

    def load(self):
        self.index = faiss.read_index(self.index_path)
```

Why custom: transparent, debuggable, no surprise behaviors from LangChain's FAISS wrapper.

---

### 5. ❌ Custom — LLM Answer Generation (`api/`)

**Library**: `openai` (official SDK)
**Model**: `gpt-4o-mini` (cheap + fast) or `gpt-3.5-turbo`

```python
import openai

def generate_answer(query: str, context_chunks: list[dict]) -> dict:
    context = "\n\n".join([c["chunk_text"] for c in context_chunks])
    sources = list(set([c["file_name"] for c in context_chunks]))

    response = openai.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a helpful assistant. Answer using ONLY the context below. "
                    "If the answer is not found, say: "
                    "'I don't know based on the provided documents.'"
                )
            },
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion: {query}"
            }
        ],
        max_tokens=500,
        temperature=0.2,
    )

    return {
        "answer": response.choices[0].message.content,
        "sources": sources,
    }
```

Why custom: direct control over system prompt, temperature, source extraction, and cost.

---

### 6. ❌ Custom — Caching *(Exceptional Feature)*

**Library**: `diskcache`

```python
import diskcache
import hashlib

cache = diskcache.Cache("store/query_cache")

def cached_ask(query: str):
    key = hashlib.md5(query.encode()).hexdigest()
    if key in cache:
        return cache[key]
    result = run_rag_pipeline(query)
    cache.set(key, result, expire=3600)  # 1 hour TTL
    return result
```

---

## Dependencies (`requirements.txt`)

```
# LangChain — only for loader + splitter
langchain
langchain-community
google-api-python-client
google-auth-oauthlib

# Custom embedding
sentence-transformers

# Custom vector store
faiss-cpu

# Custom LLM call
openai

# API
fastapi
uvicorn
pydantic
python-dotenv

# Caching (optional)
diskcache
```

---

## What to Avoid

| ❌ Avoid | ✅ Use Instead | Reason |
|---|---|---|
| `LangChain RetrievalQA` chain | Custom retrieval + LLM call | Shows you understand the pipeline |
| `LangChain FAISS` wrapper | Raw `faiss-cpu` | Transparent, no hidden behavior |
| `LangChain OpenAI` wrapper | `openai` SDK directly | Direct prompt control |
| LangGraph | Nothing — skip entirely | Overkill for a linear RAG pipeline |
| `PyPDF2` | Not needed — Drive loader handles PDFs | Unmaintained library |
| Pinecone | `faiss-cpu` | Free, local, no account needed |
