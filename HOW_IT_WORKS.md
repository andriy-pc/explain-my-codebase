# 🏗️ How It Works

The system is a standard RAG pipeline with four stages:

```
[Source .py files]
       │
       ▼
  1. File Loader          — walks the repo directory, reads all .py files
       │
       ▼
  2. Chunker              — splits each file into overlapping token windows
       │
       ▼
  3. Embedding Model      — converts each chunk into a dense vector
       │
       ▼
  4. FAISS Vector Store   — stores and indexes all vectors locally
       │
       ▼
  [Index saved to disk]

       │  (at query time)
       ▼
  5. Query Embedding      — embeds the user's question
       │
       ▼
  6. FAISS Search         — retrieves top-k most similar chunks
       │
       ▼
  7. Results              — displays file path, line range, and code snippet
```

---

## 📂 Supported File Types

| Extension | Status |
|-----------|--------|
| `.py`     | ✅ Supported |

---

## ⚙️ Chunking Strategy

Chunking is the most important step for retrieval quality. The following approach is used:

- **Chunk size:** 200–500 tokens per chunk (configurable)
- **Overlap:** ~50 tokens between consecutive chunks to preserve context across boundaries
- **Unit:** Chunks are split on logical boundaries where possible (function definitions, class declarations) before falling back to token count
- **Metadata attached to each chunk:**
  - Source file path (relative to repo root)
  - Start and end line numbers
  - Raw source text

This means results always tell you *exactly* where in the codebase the relevant code lives.

---

## 🧠 Embedding Models

Two embedding backends are supported. Choose based on your needs:

### Option A — OpenAI `text-embedding-ada-002` (recommended for quality)

- Requires an OpenAI API key
- High-quality embeddings optimised for semantic similarity
- Costs apply per token (very cheap for typical codebases)
- Set via environment variable: `OPENAI_API_KEY=sk-...`

### Option B — `sentence-transformers` (local, free, offline)

- Runs entirely on your machine — no API key, no cost, no data leaving your system
- Recommended model: `all-MiniLM-L6-v2` (fast, small, good quality)
- Slightly lower retrieval quality than OpenAI for code, but very capable
- No internet connection required after the model is downloaded

You select the backend at index-build time via a CLI flag (see [Usage](#-usage)).

---

## 🗄️ Vector Store — FAISS

All embeddings are stored in a **FAISS** (Facebook AI Similarity Search) index on local disk.

- Flat L2 index by default (exact search, good for repos up to ~50k chunks)
- Index is saved as `index.faiss` + `metadata.json` in a configurable output directory
- Rebuilding the index re-processes all files from scratch
- No external database or server required

---

## 🛠️ Prerequisites

- Python **3.13+**
- `pip` or a virtual environment manager (`venv`, `conda`, etc.)
- *(Optional)* An OpenAI API key if using the OpenAI embedding backend

---

## 📦 Installation

```bash
# Install uv
pipx install uv

# Create and activate a virtual environment
uv venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# Install dependencies
uv sync --all-groups
```

### Dependencies overview

| Package                   | Purpose                     |
|---------------------------|-----------------------------|
| `faiss-cpu`               | Vector similarity search    |
| `sentence-transformers`   | Local embedding model       |
| `openai`                  | OpenAI embedding API client |
| `tiktoken`                | Token counting for chunking |
| `sqlalchemy`              | Metadata storage ORM        |
| `langchain-text-splitters` | Python text splitter        |
| `tqdm` | Display embedding progress  |

---

## 🚀 Usage

### Step 1 — Build the Index

Index a repository using the **local** embedding model:

```bash
python main.py index -t {full path to repo} -b local
```

Index using the **OpenAI** embedding model:

```bash
OPENAI_API_KEY=sk-... 
python main.py index -t {full path to repo} -b openai
```

Options:

| Flag               | Default            | Description                            |
|--------------------|--------------------|----------------------------------------|
| `-t` / `--target`  | `.`                  | Target repo root folder                |
| `-b` / `--backend` | `local`            | Embedding backend: `local` or `openai` |

---

### Step 2 — Query the Index

```bash
python main.py query -q "Where is authentication implemented?" -t {full path to repo} -k 3 -b openai
```

Options:

| Flag              | Default | Description                            |
|-------------------|---------|----------------------------------------|
| `-q` / `--query`  |         | Question related to repo               |
| `-t` / `--target` | `.`     | Target repo root folder                |
| `-b` / `--backend` | `local` | Embedding backend: `local` or `openai` |
| `-k` | `1`     | Number of search results to display    |

---

