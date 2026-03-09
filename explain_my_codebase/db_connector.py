import logging
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from sqlalchemy import MetaData, create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from explain_my_codebase.constants import METADATA_STORAGE_DIR, METADATA_DB_NAME

logger = logging.getLogger(__name__)

class DBConnector:  # pragma: no cover
    """Used to generate in memory DB engine for a test environment."""

    def __init__(self, target_path: str) -> None:
        DBConnector.create_db_folder_if_necessary(target_path)

        self.target_path = target_path

        self._in_memory_async_engine = None
        self._in_memory_async_session = None

        self._sync_engine = None
        self._sync_session = None

    @classmethod
    def create_db_folder_if_necessary(cls, target_path) -> None:
        metadata_dir = Path(f"{target_path}/{METADATA_STORAGE_DIR}")
        if not metadata_dir.exists():
            logger.info(f"Creating DB folder at \"{str(metadata_dir)}\"")
            metadata_dir.mkdir()

    # @asynccontextmanager
    # async def generate_in_memory_async_engine(self, orm_base: DeclarativeBase) -> AsyncGenerator[None, None]:
    #
    #     # SQLite compatibility
    #     self._remove_autoincrement_from_metadata(orm_base.metadata)
    #
    #     self._in_memory_async_engine = create_async_engine("sqlite+aiosqlite:///:memory:", echo=False)
    #
    #     async with self._in_memory_async_engine.begin() as conn:
    #         await conn.run_sync(orm_base.metadata.create_all)
    #
    #     self._in_memory_async_session = async_sessionmaker(self._in_memory_async_engine, expire_on_commit=False)
    #
    #     for table_name in orm_base.metadata.tables.keys():
    #         await self.alter_async_table_to_support_sqlite(table_name, self._in_memory_async_engine)
    #
    #     try:
    #         yield
    #     finally:
    #         await self._in_memory_async_engine.dispose()
    #

    @contextmanager
    def generate_sync_engine(self, orm_base: DeclarativeBase): # type: ignore
        # SQLite compatibility
        self._remove_autoincrement_from_metadata(orm_base.metadata)

        self._sync_engine = create_engine(f"sqlite:///{self.target_path}/{METADATA_STORAGE_DIR}/{METADATA_DB_NAME}", echo=False)

        with self._sync_engine.begin() as conn:
            orm_base.metadata.create_all(conn)

        self._sync_session = sessionmaker(self._sync_engine, expire_on_commit=False)

        try:
            yield
        finally:
            self._sync_engine.dispose()

    @contextmanager
    def get_sync_session(self, *args, **kwargs) -> Iterator[Session]: # type: ignore

        sync_session = self._sync_session() # type: ignore
        try:
            yield sync_session
        finally:
            sync_session.close()

    def _remove_autoincrement_from_metadata(self, metadata: MetaData) -> None:
        """Remove autoincrement only for tables with composite primary keys (SQLite compatibility)."""
        for table in metadata.tables.values():
            pk_columns = [c for c in table.columns if c.primary_key]

        # Only modify tables with composite PKs
        if len(pk_columns) > 1:
            for column in pk_columns:
                if column.autoincrement:
                    column.autoincrement = False
