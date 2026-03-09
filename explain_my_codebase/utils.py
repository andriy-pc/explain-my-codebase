import logging
from pathlib import Path

from explain_my_codebase.constants import (
    ENCODING_NAME,
    LOCAL_MODEL,
    MODELS_CACHE_DIR,
    OPENAI_MODEL, EXPLAIN_MY_CODEBASE_CACHE_DIR,
)
from settings import get_embedder_settings

logger = logging.getLogger(__name__)

def get_encoding_name_based_on_model(model_name: str) -> str:
    if model_name in (OPENAI_MODEL, LOCAL_MODEL):
        return ENCODING_NAME

    raise RuntimeError("Unknown model")

def local_model_cache_exists(target_path: str) -> bool:
    models_cache_path = Path(f"{target_path}/{MODELS_CACHE_DIR}")
    if models_cache_path.exists() and models_cache_path.is_dir():
        local_model_cache_path = Path(
            f"{target_path}/{MODELS_CACHE_DIR}/models--sentence-transformers--{get_embedder_settings().local_model}"
        )
        return local_model_cache_path.exists() and local_model_cache_path.is_dir()
    else:
        return False

def create_cache_folder_if_necessary(target_path: str) -> None:
    cache_path = Path(f"{target_path}/{EXPLAIN_MY_CODEBASE_CACHE_DIR}")
    if not cache_path.exists():
        logger.info(f"Creating cache folder: {cache_path}")
        cache_path.mkdir()

def target_was_indexed(target_path: str) -> bool:
    cache_path = Path(f"{target_path}/{EXPLAIN_MY_CODEBASE_CACHE_DIR}")
    return cache_path.exists()
