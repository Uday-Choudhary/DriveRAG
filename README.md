# DriveRAG — AI-Powered Search over Google Drive

> Ask natural language questions and get precise, grounded answers drawn directly from your Google Drive documents — with full source citations.

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.35%2B-red)](https://streamlit.io)
[![Groq](https://img.shields.io/badge/LLM-Groq%20%28Free%29-orange)](https://console.groq.com)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

---

## What Is DriveRAG?

DriveRAG is a **Retrieval-Augmented Generation (RAG)** system that turns your Google Drive into a conversational knowledge base.

Upload your documents to Google Drive — PDFs, Google Docs, policy manuals, research papers, meeting notes — then ask questions like:

- *"What is our refund policy?"*
- *"What does the paper say about neural network architectures?"*
- *"How many leave days do employees get?"*

DriveRAG returns precise, grounded answers with the source document name. No hallucinations from the internet.

---

## Architecture

### Query Pipeline

```
User Query
    |
    v
Query Expansion (abbreviations: ml -> machine learning, etc.)
    |
    v
EmbeddingService  (SentenceTransformers all-MiniLM-L6-v2)
    |
    v  384-dim vector
    |
VectorStore.search()  (FAISS IndexFlatL2 + SQLite metadata)
    |
    v  top-k chunks with text + filename
    |
Context builder
    |
    v
Groq API  (llama-3.3-70b-versatile, direct SDK call)
    |
    v
Answer + source citations
```

### Sync Pipeline

```
Sync Drive
    |
    v
DriveConnector  (langchain-google-community GoogleDriveLoader)
    |
    v  LangChain Document objects
    |
DocumentChunker  (RecursiveCharacterTextSplitter, 400-char chunks)
    |
    v  chunks with metadata
    |
EmbeddingService.embed_batch()  (batched SentenceTransformers)
    |
    v  np.ndarray (n, 384)
    |
VectorStore.upsert()  (FAISS + SQLite)
    |
    v
store/drive.index  (persisted to disk)
```

---

## Technology Stack

| Layer | Tool | Approach |
|---|---|---|
| Google Drive loading | `langchain-google-community` `GoogleDriveLoader` | LangChain (saves ~150 lines of OAuth boilerplate) |
| Text splitting | `RecursiveCharacterTextSplitter` | LangChain (battle-tested, paragraph-aware) |
| Embeddings | `SentenceTransformers` `all-MiniLM-L6-v2` | Custom — full control over batching and dimension |
| Vector storage | `FAISS` + `SQLite` | Custom — transparent, no hidden abstractions |
| LLM | `Groq` SDK (`llama-3.3-70b-versatile`) | Custom — direct prompt control, free tier |
| Query cache | `diskcache` | Custom — query-level, 1-hour TTL |
| UI | `Streamlit` | Single-command web interface |
| API | `FastAPI` + `uvicorn` | REST endpoints for programmatic access |

---

## Project Structure

```
DriveRAG/
├── connectors/
│   └── google_drive.py        # LangChain GoogleDriveLoader + incremental sync
├── processing/
│   └── chunker.py             # RecursiveCharacterTextSplitter wrapper
├── embedding/
│   └── embedder.py            # Custom SentenceTransformers service
├── search/
│   └── vector_store.py        # Custom FAISS + SQLite vector store
├── api/
│   ├── main.py                # FastAPI application entry point
│   ├── routes.py              # /sync-drive, /ask, /health endpoints
│   └── models.py              # Pydantic request/response models
├── store/                     # Persisted FAISS index, SQLite DB, query cache
├── streamlit_app.py           # Streamlit UI (runs standalone, no FastAPI needed)
├── .streamlit/
│   └── config.toml            # Streamlit server configuration
├── .env.example               # Environment variable template
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
└── README.md
```

---

## Setup

### Prerequisites

- Python 3.10 or higher
- A Google Cloud project with the Drive API enabled
- A free Groq API key from [console.groq.com](https://console.groq.com/keys)

---

### Step 1 — Clone and install dependencies

```bash
git clone https://github.com/your-username/DriveRAG.git
cd DriveRAG
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

---

### Step 2 — Configure environment variables

```bash
cp .env.example .env
```

Edit `.env` and fill in the following:

```env
GOOGLE_CREDENTIALS_PATH=credentials.json
GOOGLE_TOKEN_PATH=token.json

GDRIVE_FOLDER_ID=your_folder_id_here   # from Drive URL: /folders/<ID>

GROQ_API_KEY=gsk_your_key_here          # from console.groq.com/keys
GROQ_MODEL=llama-3.3-70b-versatile

TOP_K=5
CACHE_TTL=3600
```

---

### Step 3 — Set up Google Drive OAuth

1. Go to [Google Cloud Console](https://console.cloud.google.com/)
2. Create or select a project
3. Enable the **Google Drive API** under APIs & Services
4. Go to **APIs & Services > Credentials > Create Credentials > OAuth 2.0 Client ID**
5. Select **Desktop App** as the application type
6. Download the JSON file and rename it to `credentials.json`
7. Place `credentials.json` in the project root directory
8. Go to **APIs & Services > OAuth consent screen > Test users** and add your Gmail address
9. (Optional) Click **Publish App** to skip the test-user restriction

---

### Step 4 — Get a Groq API Key (free)

1. Visit [console.groq.com/keys](https://console.groq.com/keys)
2. Sign in with Google
3. Click **Create API Key** and name it `DriveRAG`
4. Copy the key (starts with `gsk_`) into your `.env` file

---

### Step 5 — Run the Streamlit UI

```bash
streamlit run streamlit_app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

**First run:**
1. Enter your Groq API key and Google Drive Folder ID in the sidebar
2. Click **Sync Drive Now** — a browser window will open for Google OAuth (one-time only)
3. After authorizing, `token.json` is saved automatically
4. Once sync completes, start asking questions in the chat

---

## Streamlit Cloud Deployment

DriveRAG can be deployed to [Streamlit Community Cloud](https://streamlit.io/cloud) for free.

### Step 1 — Push to GitHub

```bash
git init
git add .
git commit -m "Initial commit"
git remote add origin https://github.com/your-username/DriveRAG.git
git push -u origin main
```

**Important:** Make sure `.gitignore` excludes sensitive files:

```gitignore
.env
credentials.json
token.json
store/
venv/
__pycache__/
*.pyc
```

### Step 2 — Deploy on Streamlit Cloud

1. Go to [share.streamlit.io](https://share.streamlit.io)
2. Sign in with GitHub
3. Click **New app**
4. Select your repository and set **Main file path** to `streamlit_app.py`
5. Click **Advanced settings** and add all environment variables from your `.env` file under **Secrets**

### Step 3 — Handle credentials securely

On Streamlit Cloud, store `credentials.json` content as a secret:

1. In Streamlit Cloud secrets, add:
```toml
[google_credentials]
content = """
{ ... paste the full contents of credentials.json here ... }
"""
```

2. Or simply set `GROQ_API_KEY` and all other variables as individual secrets.

> Note: The OAuth browser flow works differently on cloud deployments. For production use, pre-generate `token.json` locally and commit it (or store its content as a secret).

---

## Running with FastAPI (Alternative to Streamlit)

```bash
uvicorn api.main:app --reload --port 8000
```

Swagger UI available at: `http://localhost:8000/docs`

### API Reference

**POST /sync-drive**

```json
{
  "folder_id": "1abc...",
  "incremental": true
}
```

Response:
```json
{
  "status": "ok",
  "documents_loaded": 3,
  "chunks_created": 142,
  "vectors_indexed": 142
}
```

**POST /ask**

```json
{
  "query": "What is our refund policy?",
  "top_k": 5
}
```

Response:
```json
{
  "answer": "Customers are eligible for a full refund within 30 days...",
  "sources": ["hr_policy.pdf"],
  "cached": false,
  "chunks_used": 5
}
```

**GET /health**

```json
{
  "status": "ok",
  "vectors_indexed": 142,
  "model": "llama-3.3-70b-versatile"
}
```

---

## Render Deployment (Native Python)

Deploying to Render is fully supported using the provided `render.yaml` file.

1. Push your repository to GitHub.
2. Go to [dashboard.render.com](https://dashboard.render.com) > **New > Blueprint**.
3. Connect your repository. Render will automatically detect `render.yaml` and configure your web service.
4. Add your Groq API Key and Folder ID as Environment Variables in the Render Dashboard.
5. Create two **Secret Files** in Render named `credentials.json` and `token.json` and paste your local file contents into them.

For a comprehensive step-by-step deployment guide, see the [DEPLOYMENT.md](DEPLOYMENT.md) file.

---

## Key Design Decisions

**Incremental sync**
Only re-indexes files whose `modifiedTime` has changed since the last sync. State is tracked in `store/sync_state.json`. Use Force Re-Index to bypass this.

**Query expansion**
Short abbreviations (`ml`, `ai`, `dl`, `nlp`) are automatically expanded before embedding, improving retrieval accuracy without requiring users to spell out full terms.

**Query caching**
Repeated identical queries are served from `diskcache` within a configurable TTL (default 1 hour). This avoids redundant embedding and LLM API calls.

**Grounded LLM prompt**
The system prompt instructs the model to answer from context and infer where appropriate, but never fabricate information not supported by the documents.

**SQLite metadata sidecar**
FAISS stores raw float32 vectors by row ID. SQLite stores all rich metadata (filename, chunk text, doc ID, mime type) keyed by FAISS row ID. This gives full metadata access without embedding it in FAISS.

**No LangChain for embedding, retrieval, or LLM**
LangChain is used only for the Google Drive loader and text splitter — the components where it genuinely saves boilerplate. All core RAG logic (embedding, vector search, LLM call) is custom-implemented.

---

## Supported File Types

| Type | How to use |
|---|---|
| Google Docs | Indexed directly by the Drive loader |
| PDF files | Indexed via PyPDF2 text extraction |
| Word / Excel / other | Convert to Google Docs in Drive for indexing |

---

## Troubleshooting

**"0 documents found" after sync**
Your Drive folder may contain unsupported file types. The loader supports Google Docs and PDFs only. Click **Force Re-Index** to bypass incremental cache and retry.

**"Access blocked: DriveRAG has not completed Google verification"**
Go to [Google Cloud Console > OAuth consent screen > Test users](https://console.cloud.google.com/apis/credentials/consent) and add your Gmail address.

**"No module named torchvision" warnings in terminal**
These are harmless Streamlit file-watcher warnings caused by the `transformers` library's vision modules. They do not affect functionality. The `.streamlit/config.toml` file disables the watcher to suppress them.

**Groq rate limit errors**
The free Groq tier has generous limits. If you hit them, wait a few seconds and retry, or switch to `llama3-8b-8192` (faster, lighter model) in the sidebar.

---

## License

MIT License. See [LICENSE](LICENSE) for details.
