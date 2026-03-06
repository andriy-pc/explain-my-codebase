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

- Python **3.10+**
- `pip` or a virtual environment manager (`venv`, `conda`, etc.)
- *(Optional)* An OpenAI API key if using the OpenAI embedding backend

---

## 📦 Installation

# TODO: ! add uv instructions
```bash
# Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# Install dependencies
uv sync --all-groups
```

### Dependencies overview

| Package | Purpose |
|---------|---------|
| `faiss-cpu` | Vector similarity search |
| `sentence-transformers` | Local embedding model |
| `openai` | OpenAI embedding API client |
| `tiktoken` | Token counting for chunking |
| `rich` | Pretty terminal output |

---

## 🚀 Usage

### Step 1 — Build the Index

Index a repository using the **local** embedding model:

```bash
python main.py index ./my-repo --model local
```

Index using the **OpenAI** embedding model:

```bash
OPENAI_API_KEY=sk-... python main.py index ./my-repo --model openai
```

Options:

| Flag | Default | Description |
|------|---------|-------------|
| `--model` | `local` | Embedding backend: `local` or `openai` |
| `--chunk-size` | `400` | Target tokens per chunk |
| `--overlap` | `50` | Overlapping tokens between chunks |
| `--output` | `./codebase_index` | Directory to save the FAISS index |

---

### Step 2 — Query the Index

```bash
python main.py query "Where is authentication implemented?"
```

```bash
python main.py query "How does the API client handle retries?" --top-k 5
```

Options:

| Flag | Default | Description |
|------|---------|-------------|
| `--index` | `./codebase_index` | Path to a previously built index |
| `--top-k` | `3` | Number of results to return |
| `--model` | `local` | Must match the model used at index time |

---

### Example Output

```
Query: "Where is authentication implemented?"

─────────────────────────────────────────────────
Result 1  •  Score: 0.87
File:  src/auth/jwt_handler.py  (lines 12–54)
─────────────────────────────────────────────────
def verify_token(token: str) -> dict:
    """
    Decodes and validates a JWT token.
    Raises AuthError if the token is expired or invalid.
    """
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        return payload
    except jwt.ExpiredSignatureError:
        raise AuthError("Token has expired")
    ...

─────────────────────────────────────────────────
Result 2  •  Score: 0.81
File:  src/middleware/auth_middleware.py  (lines 3–28)
─────────────────────────────────────────────────
...
```

Each result shows:
- **Relevance score** (cosine similarity, 0–1)
- **File path** relative to the indexed repo root
- **Line range** so you can jump directly to it
- **Raw code snippet** for immediate reading

---

## 📁 Project Structure

```
explain-my-codebase/
├── main.py                  # CLI entry point
├── indexer/
│   ├── loader.py            # File discovery and reading
│   ├── chunker.py           # Token-aware code chunking
│   └── embedder.py          # Embedding backend (local / OpenAI)
├── store/
│   └── faiss_store.py       # FAISS index build, save, load, search
├── query/
│   └── retriever.py         # Query embedding + top-k retrieval
├── requirements.txt
└── README.md
```
---

