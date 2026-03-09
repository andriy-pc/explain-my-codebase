import abc
from abc import ABC

from explain_my_codebase.data_models import EmbeddingMetadataModel


class BaseMetadataStorage(ABC):

    @abc.abstractmethod
    def store_metadata(self, embedding_metadata_models: list[EmbeddingMetadataModel]) -> None: ...

    @abc.abstractmethod
    def find_by_vector_ids(self, vector_ids: list[int]) -> list[EmbeddingMetadataModel]: ...
