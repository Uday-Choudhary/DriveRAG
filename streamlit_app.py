"""
streamlit_app.py
----------------
Streamlit UI for DriveRAG.

Run with:
    streamlit run streamlit_app.py

No separate FastAPI server needed — uses DriveRAG modules directly.
"""

from __future__ import annotations

import hashlib
import os
import re
import sys
import time
from pathlib import Path

import diskcache
import groq
import streamlit as st
from dotenv import load_dotenv

# Limit PyTorch threads to prevent Out Of Memory (OOM) errors on Render Free Tier
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

# ── Path & env setup ──────────────────────────────────────────────────────────
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")

# ── Cloud Deployment Secrets Injection ────────────────────────────────────────
# Write Google credentials from Streamlit secrets (cloud deployment only)
try:
    if hasattr(st, "secrets") and "google" in st.secrets:
        _creds_path = ROOT / "credentials.json"
        _token_path = ROOT / "token.json"
        if not _creds_path.exists() and st.secrets.google.get("credentials_json"):
            _creds_path.write_text(st.secrets.google.credentials_json)
        if not _token_path.exists() and st.secrets.google.get("token_json"):
            _token_path.write_text(st.secrets.google.token_json)
except Exception:
    # st.secrets raises an error if secrets.toml is missing (e.g. running locally)
    pass

# Write Google credentials from standard environment variables (Render/Docker deployment)
_creds_env = os.getenv("GOOGLE_CREDENTIALS_JSON")
_token_env = os.getenv("GOOGLE_TOKEN_JSON")
_creds_path = ROOT / "credentials.json"
_token_path = ROOT / "token.json"

if _creds_env and not _creds_path.exists():
    _creds_path.write_text(_creds_env)
if _token_env and not _token_path.exists():
    _token_path.write_text(_token_env)

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="DriveRAG — AI over your Google Drive",
    page_icon="R",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

#MainMenu, footer, header { visibility: hidden; }

.stApp {
    background: linear-gradient(135deg, #0a0e1a 0%, #0d1526 50%, #0a0e1a 100%);
    min-height: 100vh;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f1729 0%, #111d35 100%);
    border-right: 1px solid rgba(99, 102, 241, 0.2);
}

.brand-header {
    background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 50%, #a78bfa 100%);
    border-radius: 16px;
    padding: 20px;
    text-align: center;
    margin-bottom: 24px;
    box-shadow: 0 8px 32px rgba(99, 102, 241, 0.3);
}
.brand-header h1 {
    color: white !important;
    font-size: 1.6rem !important;
    font-weight: 700 !important;
    margin: 0 !important;
    letter-spacing: -0.5px;
}
.brand-header p {
    color: rgba(255,255,255,0.85) !important;
    font-size: 0.8rem !important;
    margin: 4px 0 0 0 !important;
}

.stat-row {
    display: flex;
    gap: 10px;
    margin: 12px 0;
}
.stat-card {
    flex: 1;
    background: rgba(99, 102, 241, 0.1);
    border: 1px solid rgba(99, 102, 241, 0.25);
    border-radius: 10px;
    padding: 12px 10px;
    text-align: center;
}
.stat-card .stat-num {
    font-size: 1.4rem;
    font-weight: 700;
    color: #818cf8;
}
.stat-card .stat-label {
    font-size: 0.65rem;
    color: #94a3b8;
    text-transform: uppercase;
    letter-spacing: 0.5px;
    margin-top: 2px;
}

.section-label {
    font-size: 0.7rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 1px;
    color: #64748b;
    margin: 20px 0 10px 0;
}

.page-header {
    text-align: center;
    padding: 40px 0 20px 0;
}
.page-header h1 {
    background: linear-gradient(135deg, #818cf8, #c084fc, #e879f9);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    font-size: 2.8rem;
    font-weight: 800;
    margin: 0;
    letter-spacing: -1px;
}
.page-header p {
    color: #64748b;
    font-size: 1rem;
    margin-top: 8px;
}

.source-badges {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin-top: 10px;
}
.source-badge {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    background: rgba(16, 185, 129, 0.12);
    border: 1px solid rgba(16, 185, 129, 0.3);
    border-radius: 20px;
    padding: 3px 10px;
    font-size: 0.72rem;
    color: #34d399;
    font-weight: 500;
}

.cache-badge {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    background: rgba(245, 158, 11, 0.1);
    border: 1px solid rgba(245, 158, 11, 0.25);
    border-radius: 20px;
    padding: 2px 8px;
    font-size: 0.68rem;
    color: #fbbf24;
    margin-left: 6px;
}

.chunk-info {
    font-size: 0.68rem;
    color: #475569;
    margin-top: 6px;
}

.welcome-card {
    background: linear-gradient(135deg, rgba(99,102,241,0.08) 0%, rgba(139,92,246,0.08) 100%);
    border: 1px solid rgba(99,102,241,0.2);
    border-radius: 20px;
    padding: 40px;
    text-align: center;
    max-width: 600px;
    margin: 60px auto 0 auto;
}
.welcome-card h2 {
    color: #e2e8f0 !important;
    font-size: 1.5rem !important;
    font-weight: 700 !important;
}
.welcome-card p {
    color: #94a3b8 !important;
    font-size: 0.9rem !important;
    line-height: 1.6 !important;
}

.steps {
    display: flex;
    gap: 12px;
    margin-top: 20px;
    flex-wrap: wrap;
    justify-content: center;
}
.step-card {
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 12px;
    padding: 14px 18px;
    flex: 1;
    min-width: 140px;
    text-align: center;
}
.step-card .step-num {
    font-size: 1.2rem;
    font-weight: 700;
    color: #818cf8;
}
.step-card .step-text {
    font-size: 0.75rem;
    color: #94a3b8;
    margin-top: 6px;
}

.stButton > button {
    background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 100%);
    color: white;
    border: none;
    border-radius: 10px;
    font-weight: 600;
    font-size: 0.85rem;
    padding: 10px 20px;
    width: 100%;
    transition: all 0.2s ease;
    box-shadow: 0 4px 15px rgba(99, 102, 241, 0.3);
}
.stButton > button:hover {
    transform: translateY(-1px);
    box-shadow: 0 6px 20px rgba(99, 102, 241, 0.4);
}

.danger-btn > button {
    background: rgba(239, 68, 68, 0.1) !important;
    border: 1px solid rgba(239, 68, 68, 0.3) !important;
    color: #f87171 !important;
    box-shadow: none !important;
}
.danger-btn > button:hover {
    background: rgba(239, 68, 68, 0.2) !important;
    box-shadow: none !important;
}

.stTextInput input, .stTextArea textarea {
    background: rgba(15, 23, 42, 0.6) !important;
    border: 1px solid rgba(99, 102, 241, 0.25) !important;
    border-radius: 8px !important;
    color: #e2e8f0 !important;
}
.stSelectbox > div > div {
    background: rgba(15, 23, 42, 0.6) !important;
    border: 1px solid rgba(99, 102, 241, 0.25) !important;
    color: #e2e8f0 !important;
    border-radius: 8px !important;
}

.stTextInput label, .stSelectbox label, .stSlider label, .stCheckbox label {
    color: #94a3b8 !important;
    font-size: 0.8rem !important;
    font-weight: 500 !important;
}
</style>
""", unsafe_allow_html=True)


# ── Session state ─────────────────────────────────────────────────────────────
def init_session():
    defaults = {
        "messages": [],
        "vectors_indexed": 0,
        "docs_indexed": 0,
        "last_sync": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val

init_session()


# ── Cached singletons ─────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def get_embedder():
    from embedding.embedder import EmbeddingService
    return EmbeddingService()


@st.cache_resource(show_spinner=False)
def get_vector_store():
    from search.vector_store import VectorStore
    return VectorStore(dim=384)


@st.cache_resource(show_spinner=False)
def get_disk_cache():
    cache_dir = ROOT / "store" / "query_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return diskcache.Cache(str(cache_dir))


# ── Core logic ────────────────────────────────────────────────────────────────
def clear_sync_state() -> None:
    sync_file = ROOT / "store" / "sync_state.json"
    sync_file.parent.mkdir(parents=True, exist_ok=True)
    sync_file.write_text("{}")


def run_sync(folder_id: str, incremental: bool) -> dict:
    from connectors.google_drive import DriveConnector
    from processing.chunker import DocumentChunker

    connector = DriveConnector(folder_id=folder_id)
    docs = connector.load(incremental=incremental)

    vs = get_vector_store()

    if not docs:
        already_has_vectors = vs.total_vectors() > 0
        return {
            "documents_loaded": 0,
            "chunks_created": 0,
            "vectors_indexed": vs.total_vectors(),
            "message": (
                "No new or changed documents found. Index is up-to-date."
                if already_has_vectors
                else "Drive returned 0 documents. Your folder may contain unsupported file types. "
                     "Supported: Google Docs and PDFs. Try Force Re-Index or check your folder."
            ),
            "skipped": True,
            "empty_drive": not already_has_vectors,
        }

    chunker = DocumentChunker()
    chunks = chunker.chunk(docs)

    embedder = get_embedder()
    texts = [c.page_content for c in chunks]
    embeddings = embedder.embed_batch(texts)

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

    vs.upsert(embeddings, metadata_list)
    vs.save()

    get_disk_cache().clear()

    return {
        "documents_loaded": len(docs),
        "chunks_created": len(chunks),
        "vectors_indexed": vs.total_vectors(),
        "message": f"Successfully indexed {len(docs)} doc(s) as {len(chunks)} chunks.",
        "skipped": False,
        "empty_drive": False,
    }


def run_query(query: str, top_k: int, api_key: str, model: str) -> dict:
    cache = get_disk_cache()
    cache_key = hashlib.md5(
        f"{query.strip().lower()}|{top_k}|{model}".encode()
    ).hexdigest()
    cached_result = cache.get(cache_key)
    if cached_result:
        return {**cached_result, "cached": True}

    # Expand common abbreviations for better embedding match
    _EXPANSIONS = {
        r"\bml\b": "machine learning",
        r"\bdl\b": "deep learning",
        r"\bai\b": "artificial intelligence",
        r"\bnlp\b": "natural language processing",
        r"\bcv\b": "computer vision",
        r"\bnn\b": "neural network",
        r"\bllm\b": "large language model",
    }
    search_query = query.lower()
    for abbr, full in _EXPANSIONS.items():
        search_query = re.sub(abbr, full, search_query, flags=re.IGNORECASE)

    embedder = get_embedder()
    query_vec = embedder.embed_query(search_query)

    vs = get_vector_store()
    if vs.total_vectors() == 0:
        return {
            "answer": "No documents are indexed yet. Please click Sync Drive in the sidebar first.",
            "sources": [],
            "cached": False,
            "chunks_used": 0,
        }

    chunks = vs.search(query_vec, top_k=top_k)
    if not chunks:
        return {
            "answer": "No relevant information found in your documents.",
            "sources": [],
            "cached": False,
            "chunks_used": 0,
        }

    context = "\n\n".join(
        f"[Source: {c['file_name']}]\n{c['chunk_text']}" for c in chunks
    )
    sources = list(dict.fromkeys(c["file_name"] for c in chunks))

    client = groq.Groq(api_key=api_key)
    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a helpful assistant that answers questions based on the "
                    "document context provided. Your answers must be grounded in the context. "
                    "You may infer and summarise from the context — you do not need a "
                    "word-for-word match. If the context contains relevant information even "
                    "implicitly, use it to answer. Only say 'I don't know based on the "
                    "provided documents' if the context is truly unrelated to the question. "
                    "Always cite the source document name in your answer."
                ),
            },
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion: {query}",
            },
        ],
        max_tokens=600,
        temperature=0.3,
    )
    answer = response.choices[0].message.content.strip()

    result = {
        "answer": answer,
        "sources": sources,
        "cached": False,
        "chunks_used": len(chunks),
    }
    cache.set(cache_key, result, expire=int(os.getenv("CACHE_TTL", "3600")))
    return result


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div class="brand-header">
        <h1>DriveRAG</h1>
        <p>AI-powered search over your Google Drive</p>
    </div>
    """, unsafe_allow_html=True)

    vs = get_vector_store()
    current_vectors = vs.total_vectors()
    st.markdown(f"""
    <div class="stat-row">
        <div class="stat-card">
            <div class="stat-num">{current_vectors:,}</div>
            <div class="stat-label">Vectors</div>
        </div>
        <div class="stat-card">
            <div class="stat-num">{len(st.session_state.messages)}</div>
            <div class="stat-label">Messages</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    if st.session_state.last_sync:
        st.markdown(
            f'<div style="font-size:0.7rem;color:#475569;text-align:center;margin-bottom:8px">'
            f'Last sync: {st.session_state.last_sync}</div>',
            unsafe_allow_html=True,
        )

    st.divider()

    st.markdown('<div class="section-label">Configuration</div>', unsafe_allow_html=True)

    groq_api_key = st.text_input(
        "Groq API Key",
        value=os.getenv("GROQ_API_KEY", ""),
        type="password",
        placeholder="gsk_...",
        help="Get your free key at console.groq.com/keys",
    )

    groq_model = st.selectbox(
        "Model",
        options=[
            "llama-3.3-70b-versatile",
            "llama3-8b-8192",
            "mixtral-8x7b-32768",
            "gemma2-9b-it",
        ],
        index=0,
        help="llama-3.3-70b-versatile is recommended for RAG tasks",
    )

    folder_id = st.text_input(
        "Google Drive Folder ID",
        value=os.getenv("GDRIVE_FOLDER_ID", ""),
        placeholder="1BxiMVs0XRA5...",
        help="From the Drive URL: /folders/<FOLDER_ID>",
    )

    top_k = st.slider(
        "Chunks to Retrieve (top-k)",
        min_value=1,
        max_value=15,
        value=int(os.getenv("TOP_K", "5")),
        help="More chunks = more context but slower response",
    )

    incremental = st.checkbox(
        "Incremental sync",
        value=True,
        help="Only re-index files modified since last sync",
    )

    st.divider()

    st.markdown('<div class="section-label">Drive Sync</div>', unsafe_allow_html=True)

    if st.button("Sync Drive Now", use_container_width=True):
        if not folder_id:
            st.error("Please enter a Google Drive Folder ID above.")
        else:
            with st.status("Syncing Google Drive...", expanded=True) as status_box:
                try:
                    st.write("Connecting to Google Drive...")
                    result = run_sync(folder_id, incremental)

                    if result["skipped"]:
                        if result.get("empty_drive"):
                            st.write("0 documents found in your Drive folder.")
                            st.write("Make sure the folder contains Google Docs or PDFs.")
                            st.write("Try clicking Force Re-Index below.")
                            status_box.update(label="No documents found", state="error")
                        else:
                            st.write(f"All docs up-to-date. {result['vectors_indexed']:,} vectors in index.")
                            status_box.update(label="Already up-to-date", state="complete")
                    else:
                        st.write(f"Loaded {result['documents_loaded']} document(s)")
                        st.write(f"Created {result['chunks_created']} chunks")
                        st.write(f"Indexed {result['vectors_indexed']:,} total vectors in FAISS")
                        status_box.update(
                            label=f"Sync complete — {result['documents_loaded']} doc(s)",
                            state="complete",
                        )

                    st.session_state.vectors_indexed = result["vectors_indexed"]
                    st.session_state.last_sync = time.strftime("%H:%M:%S")
                    st.rerun()

                except Exception as e:
                    status_box.update(label="Sync failed", state="error")
                    st.error(f"**Error:** {e}")
                    import traceback
                    st.code(traceback.format_exc(), language="python")

    st.divider()

    st.markdown('<div class="section-label">Actions</div>', unsafe_allow_html=True)

    if st.button(
        "Force Re-Index (Full)",
        use_container_width=True,
        help="Clears sync cache and re-indexes all documents from scratch",
    ):
        if not folder_id:
            st.error("Enter a Folder ID first.")
        else:
            with st.spinner("Clearing cache and re-indexing..."):
                clear_sync_state()
                try:
                    result = run_sync(folder_id, incremental=False)
                    if result["empty_drive"]:
                        st.error("Still 0 docs found. Check your folder ID and file types.")
                    else:
                        st.success(
                            f"Force re-indexed {result['documents_loaded']} doc(s). "
                            f"{result['vectors_indexed']:,} vectors indexed."
                        )
                        st.session_state.vectors_indexed = result["vectors_indexed"]
                        st.session_state.last_sync = time.strftime("%H:%M:%S")
                        st.rerun()
                except Exception as e:
                    st.error(f"Error: {e}")

    with st.container():
        st.markdown('<div class="danger-btn">', unsafe_allow_html=True)
        if st.button("Clear Chat History", use_container_width=True):
            st.session_state.messages = []
            st.rerun()
        st.markdown('</div>', unsafe_allow_html=True)


# ── Main area ─────────────────────────────────────────────────────────────────
st.markdown("""
<div class="page-header">
    <h1>Ask Your Documents</h1>
    <p>Powered by Google Drive &middot; FAISS &middot; SentenceTransformers &middot; Groq</p>
</div>
""", unsafe_allow_html=True)

if not groq_api_key:
    st.warning("Enter your Groq API Key in the sidebar to enable Q&A.", icon=None)
if not folder_id:
    st.warning("Enter your Google Drive Folder ID in the sidebar.", icon=None)

if not st.session_state.messages:
    st.markdown("""
    <div class="welcome-card">
        <h2>Welcome to DriveRAG</h2>
        <p>
            Sync your Google Drive to index your documents,
            then ask any question — answers are grounded in
            <strong>your actual files</strong>, not the internet.
        </p>
        <div class="steps">
            <div class="step-card">
                <div class="step-num">1</div>
                <div class="step-text">Add your Groq API key</div>
            </div>
            <div class="step-card">
                <div class="step-num">2</div>
                <div class="step-text">Enter your folder ID</div>
            </div>
            <div class="step-card">
                <div class="step-num">3</div>
                <div class="step-text">Click Sync Drive</div>
            </div>
            <div class="step-card">
                <div class="step-num">4</div>
                <div class="step-text">Ask your questions</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)
else:
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"], avatar="user" if msg["role"] == "user" else "assistant"):
            st.markdown(msg["content"])

            if msg["role"] == "assistant" and msg.get("sources"):
                badges_html = '<div class="source-badges">'
                for src in msg["sources"]:
                    badges_html += f'<span class="source-badge">{src}</span>'
                if msg.get("cached"):
                    badges_html += '<span class="cache-badge">Cached</span>'
                badges_html += "</div>"
                if msg.get("chunks_used"):
                    badges_html += (
                        f'<div class="chunk-info">Referenced {msg["chunks_used"]} chunk(s) '
                        f'from {len(msg["sources"])} source file(s)</div>'
                    )
                st.markdown(badges_html, unsafe_allow_html=True)


# ── Chat input ────────────────────────────────────────────────────────────────
if prompt := st.chat_input(
    "Ask anything about your documents...",
    disabled=not groq_api_key,
):
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("user", avatar="user"):
        st.markdown(prompt)

    with st.chat_message("assistant", avatar="assistant"):
        with st.spinner("Searching your documents..."):
            try:
                result = run_query(prompt, top_k, groq_api_key, groq_model)
                answer = result["answer"]
                sources = result.get("sources", [])
                cached = result.get("cached", False)
                chunks_used = result.get("chunks_used", 0)

            except groq.AuthenticationError:
                answer = "**Invalid Groq API key.** Please check the key in the sidebar."
                sources, cached, chunks_used = [], False, 0
            except groq.RateLimitError:
                answer = "**Groq rate limit reached.** Please wait a moment and try again."
                sources, cached, chunks_used = [], False, 0
            except Exception as e:
                answer = f"**Error:** {e}"
                sources, cached, chunks_used = [], False, 0

        st.markdown(answer)

        if sources:
            badges_html = '<div class="source-badges">'
            for src in sources:
                badges_html += f'<span class="source-badge">{src}</span>'
            if cached:
                badges_html += '<span class="cache-badge">Cached</span>'
            badges_html += "</div>"
            if chunks_used:
                badges_html += (
                    f'<div class="chunk-info">Referenced {chunks_used} chunk(s) '
                    f'from {len(sources)} source file(s)</div>'
                )
            st.markdown(badges_html, unsafe_allow_html=True)

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "sources": sources,
        "cached": cached,
        "chunks_used": chunks_used,
    })
