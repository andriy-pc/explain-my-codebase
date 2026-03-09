import logging

import numpy as np
from sentence_transformers import SentenceTransformer

from explain_my_codebase.constants import MODELS_CACHE_DIR
from explain_my_codebase.data_models import CodeChunk, EmbeddedChunk
from explain_my_codebase.embedder.base_embedder import BaseEmbedder
from explain_my_codebase.utils import local_model_cache_exists
from settings import EmbedderSettings

logger = logging.getLogger(__name__)


class LocalEmbedder(BaseEmbedder):
    """Embed using a sentence-transformers model running entirely on-device.

    No API key or internet connection required after the model is downloaded.
    Default model: all-MiniLM-L6-v2  (384-dim, fast, good quality).
    """

    def __init__(self, target_path: str, config: EmbedderSettings) -> None:

        model_name = config.local_model
        logger.info("Loading local model '%s' (this may take a moment on first run) …", model_name)
        local_files_only = local_model_cache_exists(target_path)
        self._model = SentenceTransformer(
            model_name, cache_folder=f"{target_path}/{MODELS_CACHE_DIR}", local_files_only=local_files_only
        )
        self._batch_size = config.effective_batch_size()
        self._dim: int = self._model.get_sentence_embedding_dimension() # type: ignore
        logger.info(
            "LocalEmbedder ready (model=%s, dim=%d, batch=%d)",
            model_name,
            self._dim,
            self._batch_size,
        )

    def embed_text(self, text: str) -> list[float]:
        vector = self._model.encode(
            text,
            show_progress_bar=False,  # progress handled by BaseEmbedder
            convert_to_numpy=True,
            normalize_embeddings=True,  # cosine similarity ≡ dot product after L2-norm
        )

        float_vector = vector.tolist()
        return float_vector

    @property
    def dimension(self) -> int:
        return self._dim

    def _embed_code_chunks(self, code_chunks: list[CodeChunk]) -> list[EmbeddedChunk]:
        """Encode *texts* in batches and return embeddings as Python lists."""
        texts: list[str] = [chunk.content for chunk in code_chunks]
        vectors: np.ndarray = self._model.encode(
            texts,
            batch_size=self._batch_size,
            show_progress_bar=False,  # progress handled by BaseEmbedder
            convert_to_numpy=True,
            normalize_embeddings=True,  # cosine similarity ≡ dot product after L2-norm
        )
        float_vectors = vectors.tolist()
        return [EmbeddedChunk(chunk=chunk, embedding=vec) for chunk, vec in zip(code_chunks, float_vectors)]
