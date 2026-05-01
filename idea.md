# 💡 Project Idea — DriveRAG: Your Personal AI over Google Drive

## Overview

**DriveRAG** is an intelligent document Q&A system that connects directly to your Google Drive, ingests your files (PDFs, Docs, TXT), and lets you ask natural language questions — getting back precise, grounded answers with source citations.

Think of it as **ChatGPT trained on your own Google Drive** — no hallucinations from the internet, only answers drawn from your actual documents.

---

## The Core Idea

Most teams store critical knowledge in Google Drive — SOPs, policies, contracts, onboarding docs, meeting notes. But finding the right information is slow and frustrating. DriveRAG solves this by turning your Drive into a **searchable, conversational knowledge base**.

---

## How It Works (User Flow)

```
User syncs Google Drive
        ↓
LangChain GoogleDriveLoader fetches PDFs, Docs, TXTs
        ↓
LangChain RecursiveCharacterTextSplitter chunks documents
        ↓
Custom EmbeddingService (SentenceTransformers) embeds each chunk
        ↓
Custom VectorStore (FAISS) stores vectors + metadata
        ↓
User asks: "What is our refund policy?"
        ↓
Custom query embed → Custom FAISS retrieval → Custom LLM call
        ↓
Response: { "answer": "...", "sources": ["policy.pdf"] }
```

---

## Hybrid Approach — Best of Both Worlds

This project uses a **deliberate hybrid strategy**:

| Component | Approach | Why |
|---|---|---|
| Google Drive loading | LangChain `GoogleDriveLoader` | Saves boilerplate OAuth + export logic |
| Text splitting | LangChain `RecursiveCharacterTextSplitter` | Battle-tested, paragraph-aware |
| Embedding | **Custom** (SentenceTransformers) | Full control over model + batching |
| Vector storage | **Custom** (FAISS) | No hidden abstractions, easy to debug |
| LLM call | **Custom** (OpenAI SDK) | Direct prompt control, source extraction |

This shows **RAG fundamentals knowledge** — not just wrapper usage — which is exactly what this assignment evaluates.

---

## Key Value Propositions

- **Private & Grounded** — Only answers from your documents, no hallucinated external info
- **Source-Cited Answers** — Every answer comes with the originating document name
- **Zero Manual Tagging** — Just sync Drive and ask; the system handles chunking and indexing
- **Extensible** — Easy to add Notion, Confluence, Slack as future connectors

---

## What Makes This Stand Out

| Feature | Baseline | This Project |
|---|---|---|
| Chunking | Fixed-size | Semantic / paragraph-aware (LangChain splitter) |
| Drive Integration | Manual OAuth | LangChain GoogleDriveLoader |
| Embedding | Black-box | Custom SentenceTransformers batch embedder |
| Vector Search | Black-box | Custom FAISS with metadata sidecar |
| LLM Call | Black-box chain | Custom prompt + OpenAI SDK direct call |
| Sync | One-time | Incremental (only new/changed files) |
| Caching | None | Query-level cache to avoid re-embedding |

---

## Real-World Use Case (Assignment Test)

Upload your company's HR policy, compliance SOP, and product manual. Then ask:
- *"What is our refund policy?"*
- *"How many leave days do employees get?"*
- *"What are the data privacy compliance steps?"*

DriveRAG will return precise answers drawn directly from those documents.
