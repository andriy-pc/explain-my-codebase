import logging
import shutil
from pathlib import Path

import click
from sqlalchemy import select

from explain_my_codebase.constants import OPENAI_MODEL, LOCAL_MODEL
from explain_my_codebase.db_connector import DBConnector
from explain_my_codebase.db_models import Base, EmbeddingMetadata
from explain_my_codebase.embedder.embedder_factory import build_embedder
from explain_my_codebase.indexer.chunker import chunk_files
from explain_my_codebase.indexer.loader import load_repository
from explain_my_codebase.storage.db_metadata_storer import DBMetadataStorage
from explain_my_codebase.storage.embeddings_storage import EmbeddingsStorage
from explain_my_codebase.utils import create_cache_folder_if_necessary, target_was_indexed
from settings import get_embedder_settings

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logging.getLogger("faiss").setLevel(logging.ERROR)
logging.getLogger("sentence_transformers").setLevel(logging.ERROR)
logging.getLogger("transformers").setLevel(logging.ERROR)
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
logging.getLogger("openai").setLevel(logging.ERROR)

logger = logging.getLogger(__name__)

db_connector: DBConnector | None = None

def get_db_connector(target_path: str | None) -> DBConnector:
    global db_connector
    if db_connector is None and target_path is None:
        raise RuntimeError("Unable to init DB connector without target path")
    elif db_connector is None:
        db_connector = DBConnector(target_path)
    return db_connector


@click.group()
def cli() -> None:
    pass

@click.command()
@click.option("-t", "--target", default=".", help="Taget repo root dir to index. By default current folder will be scanned. Currently does FULL (re-)indexing")
@click.option("-b", "--backend", default="local", help=f"Embedding backend. Available options: \n\t * local (using \"{LOCAL_MODEL}\"); \n\t * openai (using \"{OPENAI_MODEL}\" model; requires OPENAI_API_KEY env var)")
def index(target: str, backend: str) -> None:
    logger.info(f"Indexing repo at \"{target}\"")

    create_cache_folder_if_necessary(target)

    files = load_repository(target)
    chunks = chunk_files(files)

    embedder = build_embedder(backend, target, get_embedder_settings())
    embedded_chunks = embedder.embed_code_chunks(chunks)

    _db_connector = get_db_connector(target)
    with _db_connector.generate_sync_engine(Base):
        db_metadata_storage = DBMetadataStorage(_db_connector)
        db_metadata_storage.truncate()
        embeddings_storage = EmbeddingsStorage(db_metadata_storage, target, embedder.dimension, True)

        embeddings_storage.store_embedded_chunks(embedded_chunks)

@click.command()
@click.option("-q", "--query", default=None, help="Query string")
@click.option("-t", "--target", default=".", help="Taget repo root dir to query. Defaults to current folder")
@click.option("-b", "--backend", default="local", help=f"Embedding backend. Available options: \n\t * local (using \"{LOCAL_MODEL}\"); \n\t * openai (using \"{OPENAI_MODEL}\" model; requires OPENAI_API_KEY env var)")
@click.option("-k", default=1, help="Number of search results to display. Defaults to 1")
def query(query: str, target: str, backend: str, k: int) -> None:
    if k <=0 :
        raise ValueError("Number must be greater than 0")

    if not target_was_indexed(target):
        raise ValueError("Target repo was not indexed! Run `index` command first")

    logger.info("Your query is: {}".format(query))

    embedder = build_embedder(backend, target, get_embedder_settings())
    query_vector = embedder.embed_text(query)

    _db_connector = get_db_connector(target)
    with _db_connector.generate_sync_engine(Base):
        db_metadata_storage = DBMetadataStorage(_db_connector)
        embeddings_storage = EmbeddingsStorage(db_metadata_storage, target, embedder.dimension)
        search_result = embeddings_storage.search(query_vector, k)

        if not search_result:
            logger.info(f"No results for \"{query}\"")
        else:
            for result in search_result:
                logger.info(result.user_friendly_formatting())

if __name__ == "__main__":
        cli.add_command(index)
        cli.add_command(query)

        cli()



