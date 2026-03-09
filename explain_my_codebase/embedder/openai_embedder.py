import logging
import os
import time

from explain_my_codebase.constants import (
    OPENAI_EMBEDDING_DIM,
    OPENAI_RETRY_ATTEMPTS,
    OPENAI_RETRY_BACKOFF,
)
from explain_my_codebase.data_models import CodeChunk, EmbeddedChunk
from explain_my_codebase.embedder.base_embedder import BaseEmbedder
from settings import EmbedderSettings, get_project_settings

logger = logging.getLogger(__name__)


class OpenAIEmbedder(BaseEmbedder):
    """Embed using OpenAI's text-embedding-ada-002 REST API.

    Reads the API key from the ``OPENAI_API_KEY`` environment variable.
    Retries transient failures with exponential back-off.
    """

    def __init__(self, config: EmbedderSettings) -> None:
        try:
            import openai as _openai
        except ImportError as exc:
            raise ImportError(
                "openai package is required for the OpenAI backend. " "Install it with:  pip install openai"
            ) from exc

        api_key = get_project_settings().openai_api_key
        if not api_key:
            raise EnvironmentError(
                "OPENAI_API_KEY environment variable is not set. "
                "Export it before running:  export OPENAI_API_KEY=sk-..."
            )

        self._client = _openai.OpenAI(api_key=api_key)
        self._model = config.openai_model
        self._batch_size = config.effective_batch_size()
        logger.info("OpenAIEmbedder ready (model=%s, batch=%d)", self._model, self._batch_size)

    def embed_text(self, text: str) -> list[float]:
        vectors = self._call_with_retry([text])

        return vectors[0]

    @property
    def dimension(self) -> int:
        return OPENAI_EMBEDDING_DIM

    def _embed_code_chunks(self, code_chunks: list[CodeChunk]) -> list[EmbeddedChunk]:
        """Embed *texts* in batches, retrying transient API errors."""
        all_embedded_chunks: list[EmbeddedChunk] = []

        for start in range(0, len(code_chunks), self._batch_size):
            batch = code_chunks[start : start + self._batch_size]
            texts = [chunk.content for chunk in batch]
            vectors = self._call_with_retry(texts)
            all_embedded_chunks.extend(
                [EmbeddedChunk(chunk=chunk, embedding=vec) for chunk, vec in zip(code_chunks, vectors)]
            )

        return all_embedded_chunks

    def _call_with_retry(self, texts: list[str]) -> list[list[float]]:
        last_exc: Exception | None = None
        backoff = OPENAI_RETRY_BACKOFF

        for attempt in range(1, OPENAI_RETRY_ATTEMPTS + 1):
            try:
                response = self._client.embeddings.create(
                    model=self._model,
                    input=texts,
                )
                # Response items are guaranteed to be in the same order as input.
                return [item.embedding for item in response.data]
            except Exception as exc:
                last_exc = exc
                if attempt < OPENAI_RETRY_ATTEMPTS:
                    logger.warning(
                        "OpenAI embedding call failed (attempt %d/%d): %s — retrying in %.1fs",
                        attempt,
                        OPENAI_RETRY_ATTEMPTS,
                        exc,
                        backoff,
                    )
                    time.sleep(backoff)
                    backoff *= 2

        raise RuntimeError(f"OpenAI embedding failed after {OPENAI_RETRY_ATTEMPTS} attempts") from last_exc
