import logging
from pathlib import Path

import faiss
import numpy as np

from explain_my_codebase.constants import EMBEDDING_INDEX_NAME, EMBEDDINGS_INDEX_DIR
from explain_my_codebase.data_models import EmbeddedChunk, EmbeddingMetadataModel
from explain_my_codebase.storage.base_metadata_storer import BaseMetadataStorage

logger = logging.getLogger(__name__)

class EmbeddingsStorage:

    def __init__(self, metadata_storage: BaseMetadataStorage, target_path: str, dimension: int, recreate_index: bool = False):
        self.metadata_storage = metadata_storage

        self.index_dir = Path(f"{target_path}/{EMBEDDINGS_INDEX_DIR}")
        self.index_file = self.index_dir / EMBEDDING_INDEX_NAME

        self.index = EmbeddingsStorage._load_index(self.index_dir, self.index_file, dimension, recreate_index)

    @classmethod
    def _load_index(cls, index_dir: Path, index_file: Path, dimension: int, recreate_index: bool) -> faiss.Index:
        if not recreate_index and index_dir.exists() and index_file.exists():
            return faiss.read_index(str(index_file))

        return faiss.IndexFlatL2(dimension)

    def store_embedded_chunks(self, embedded_chunks: list[EmbeddedChunk]) -> list[EmbeddingMetadataModel]:
        embeddings_metadata_to_store: list[EmbeddingMetadataModel] = []
        for index, embedded_chunk in enumerate(embedded_chunks):
            self.index.add(embedded_chunk.vector)
            embedded_chunk.vector_id = index + 1  # vector IDs start from 1
            embeddings_metadata_to_store.append(self._embedded_chunk_to_metadata_model(embedded_chunk))

        self._store_index()
        self.metadata_storage.store_metadata(embeddings_metadata_to_store)

        return embeddings_metadata_to_store

    def _store_index(self):
        if not self.index_dir.exists():
            self.index_dir.mkdir()

        faiss.write_index(self.index, str(self.index_file))

    def search(self, query: list[float], k: int) -> list[EmbeddingMetadataModel]:
        try:
            _, ids = self.index.search(np.array([query], dtype=np.float32), k)
            vector_ids = ids[0].tolist()
            return self.metadata_storage.find_by_vector_ids(vector_ids)
        except AssertionError:
            logger.error(f"Failed to fulfill search request. This error occurs when repo was indexed with different backend type (e.g. indexed with openai and searching with local backends)")
        except Exception:
            logging.exception("Unexpected exception during searching request")
            return []

    @staticmethod
    def _embedded_chunk_to_metadata_model(embedded_chunk: EmbeddedChunk) -> EmbeddingMetadataModel:
        return EmbeddingMetadataModel(
            vector_id=embedded_chunk.vector_id, # type: ignore
            chunk_id=embedded_chunk.chunk.chunk_id,
            source_path=embedded_chunk.chunk.source_path,
            relative_path=embedded_chunk.chunk.relative_path,
            content=embedded_chunk.chunk.content,
            start_line=embedded_chunk.chunk.start_line,
            end_line=embedded_chunk.chunk.end_line,
            token_count=embedded_chunk.chunk.token_count,
        )
