from sqlalchemy import select, delete

from explain_my_codebase.data_models import EmbeddingMetadataModel
from explain_my_codebase.db_connector import DBConnector
from explain_my_codebase.db_models import EmbeddingMetadata
from explain_my_codebase.storage.base_metadata_storer import BaseMetadataStorage


class DBMetadataStorage(BaseMetadataStorage):

    def __init__(self, db_connector: DBConnector) -> None:
        self.db_connector = db_connector

    def store_metadata(self, embedding_metadata_models: list[EmbeddingMetadataModel]) -> None:
        embedding_db_models = list(map(self._metadata_model_to_db_model, embedding_metadata_models))
        with self.db_connector.get_sync_session() as session, session.begin():
            session.add_all(embedding_db_models)

    def find_by_vector_ids(self, vector_ids: list[int]) -> list[EmbeddingMetadataModel]:
        with self.db_connector.get_sync_session() as session, session.begin():
            metadata_db_models = (
                session.execute(select(EmbeddingMetadata).where(EmbeddingMetadata.vector_id.in_(vector_ids)))
                .scalars()
                .all()
            )
            return list(map(self._db_to_pydantic_model, metadata_db_models))

    def truncate(self) -> None:
        with self.db_connector.get_sync_session() as session, session.begin():
                session.execute(delete(EmbeddingMetadata))

    @staticmethod
    def _metadata_model_to_db_model(metadata_model: EmbeddingMetadataModel) -> EmbeddingMetadata:
        return EmbeddingMetadata(**metadata_model.model_dump())

    @staticmethod
    def _db_to_pydantic_model(db_model: EmbeddingMetadata) -> EmbeddingMetadataModel:
        return EmbeddingMetadataModel(**db_model.to_dict())
