from enum import Enum


class EmbedderBackend(str, Enum):
    OPENAI = "openai"
    LOCAL = "local"


ENCODING_NAME = "cl100k_base"

# OpenAI backend
OPENAI_MODEL = "text-embedding-ada-002"
OPENAI_EMBEDDING_DIM = 1536
OPENAI_MAX_BATCH = 100  # max texts per API call (well within the limit)
OPENAI_RETRY_ATTEMPTS = 3
OPENAI_RETRY_BACKOFF = 2.0  # seconds; doubles on each retry

# Local backend
LOCAL_MODEL = "all-MiniLM-L6-v2"
LOCAL_EMBEDDING_DIM = 384
LOCAL_MAX_BATCH = 64  # keeps GPU/CPU memory comfortable
CHUNK_TOKENS=400
OVERLAP_TOKENS=50
MIN_CHUNK_TOKENS=20

# DIR
EXPLAIN_MY_CODEBASE_CACHE_DIR = ".explain_my_codebase"
METADATA_STORAGE_DIR = f"{EXPLAIN_MY_CODEBASE_CACHE_DIR}/.metadata_storage"
MODELS_CACHE_DIR = f"{EXPLAIN_MY_CODEBASE_CACHE_DIR}/.models_cache"
EMBEDDINGS_INDEX_DIR = f"{EXPLAIN_MY_CODEBASE_CACHE_DIR}/.embeddings_index"

# DB / INDEX
METADATA_DB_NAME = "metadata.db"
EMBEDDING_INDEX_NAME = "codebase_index"
