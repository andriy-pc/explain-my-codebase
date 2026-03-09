import logging
from abc import ABC, abstractmethod

from tqdm import tqdm

from explain_my_codebase.data_models import CodeChunk, EmbeddedChunk

logger = logging.getLogger(__name__)


class BaseEmbedder(ABC):
    """Common interface every backend must implement."""

    @abstractmethod
    def _embed_code_chunks(self, code_chunks: list[CodeChunk]) -> list[EmbeddedChunk]:
        """Return one embedding vector per text in *texts*.

        Implementations are responsible for internal batching if the list
        exceeds a single call's capacity.
        """

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Dimensionality of the embedding vectors produced."""

    @abstractmethod
    def embed_text(self, text: str) -> list[float]:
        pass

    def embed_code_chunks(
        self,
        chunks: list[CodeChunk],
        *,
        show_progress: bool = True,
    ) -> list[EmbeddedChunk]:
        """Embed a sequence of :class:`~indexer.chunker.CodeChunk` objects.

        Args:
            chunks:        Code chunks to embed.
            show_progress: Show a tqdm progress bar (falls back silently if
                           tqdm is not installed).

        Returns:
            List of :class:`EmbeddedChunk` in the same order as *chunks*.
        """
        if not chunks:
            return []

        logger.info("Embedding %d chunk(s) with %s …", len(chunks), type(self).__name__)

        embedding_chunks = self._embed_with_progress(chunks, show_progress=show_progress)

        if len(embedding_chunks) != len(chunks):
            logger.error(f"Embedded only {len(embedding_chunks)} out of {len(chunks)} chunks")

        return embedding_chunks

    def _embed_with_progress(self, code_chunks: list[CodeChunk], *, show_progress: bool) -> list[EmbeddedChunk]:
        """Call embed_texts, optionally wrapping iteration in tqdm."""

        if not show_progress or tqdm is None:
            return self._embed_code_chunks(code_chunks)

        # embed_texts handles batching internally; wrap the outer call only
        # for a coarse-grained bar at the chunk level.
        batch_size = getattr(self, "_batch_size", len(code_chunks))
        results: list[EmbeddedChunk] = []

        with tqdm(total=len(code_chunks), unit="chunk", desc="Embedding") as bar:
            for start in range(0, len(code_chunks), batch_size):
                batch = code_chunks[start : start + batch_size]
                results.extend(self._embed_code_chunks(batch))
                bar.update(len(batch))

        return results
