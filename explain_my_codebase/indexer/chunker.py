"""
indexer/chunker.py
~~~~~~~~~~~~~~~~~~
Token-aware, overlap-preserving code chunker for the
"Explain My Codebase" semantic search tool.

Responsibilities:
  - Accept a SourceFile (from loader.py)
  - Split its content into overlapping chunks of 200–500 tokens
  - Delegate splitting strategy to LangChain's PythonCodeTextSplitter, which
    walks a priority-ordered list of Python-specific separators
    ("\nclass ", "\ndef ", "\n\tdef ", "\n\n", "\n", " ", "")
    and falls back down the list automatically when a split is too large
  - Return a list of CodeChunk Pydantic models carrying the metadata the
    vector store and query result renderer need

Dependencies:
  pip install langchain-text-splitters tiktoken pydantic
"""

from __future__ import annotations

import logging
from typing import Sequence

import tiktoken
from langchain_text_splitters import PythonCodeTextSplitter

from explain_my_codebase.data_models import CodeChunk, SourceFile
from explain_my_codebase.utils import get_encoding_name_based_on_model
from settings import get_chunker_settings, get_embedder_settings

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants & defaults
# ---------------------------------------------------------------------------

DEFAULT_CHUNK_TOKENS: int = 400
DEFAULT_OVERLAP_TOKENS: int = 50
DEFAULT_MIN_CHUNK_TOKENS: int = 20


def chunk_file(source_file: SourceFile, encoding_name: str) -> list[CodeChunk]:
    """Split *source_file* into overlapping :class:`CodeChunk` instances.

    Splitting is delegated to :class:`~langchain_text_splitters.PythonCodeTextSplitter`,
    which tries Python-aware separators in priority order::

        ["\nclass ", "\ndef ", "\n\tdef ", "\n\n", "\n", " ", ""]

    If a block is still too large after splitting on the highest-priority
    separator, LangChain automatically recurses down the list.

    Args:
        source_file:   A :class:`~indexer.loader.SourceFile` as returned by
                       :func:`~indexer.loader.load_repository`.
        encoding_name: tiktoken encoding for token counting and chunk sizing.

    Returns:
        List of :class:`CodeChunk` instances in file order, with chunks
        smaller than ``config.min_chunk_tokens`` filtered out.
    """
    encoder = _get_encoding(encoding_name)

    splitter = PythonCodeTextSplitter.from_tiktoken_encoder(
        encoding_name=encoding_name,
        chunk_size=get_chunker_settings().chunk_tokens,
        chunk_overlap=get_chunker_settings().overlap_tokens,
    )

    raw_chunks: list[str] = splitter.split_text(source_file.content)

    chunks: list[CodeChunk] = []
    # Walk the original source to recover accurate line numbers for each chunk.
    search_from_line = 0

    for raw in raw_chunks:
        if not raw.strip():
            continue

        token_count = len(encoder.encode(raw))
        if token_count < get_chunker_settings().min_chunk_tokens:  # type: ignore
            logger.debug(
                "Dropping chunk with %d tokens (below min %d) in '%s'",
                token_count,
                get_chunker_settings().min_chunk_tokens,
                source_file.relative_path,
            )
            continue

        start_line, end_line = _locate_chunk(raw, source_file.lines, search_from_line)

        relative_path = str(source_file.relative_path)
        chunks.append(
            CodeChunk(
                chunk_id=f"{relative_path}:{start_line}",
                source_path=str(source_file.path),
                relative_path=relative_path,
                content=raw,
                start_line=start_line,
                end_line=end_line,
                token_count=token_count,
            )
        )

        # Next chunk can only start at or after the current one's first line,
        # accounting for overlap (it may start a few lines before end_line).
        search_from_line = max(0, start_line - 1)

    logger.debug(
        "%s → %d chunk(s) via PythonCodeTextSplitter",
        source_file.relative_path,
        len(chunks),
    )
    return chunks


def chunk_files(
    source_files: Sequence[SourceFile],
) -> list[CodeChunk]:
    """Convenience wrapper: chunk a list of :class:`SourceFile` objects.

    Returns all chunks from all files concatenated in input order.
    Per-file errors are caught and logged so one bad file never aborts the run.
    """
    all_chunks: list[CodeChunk] = []
    encoding_name = get_encoding_name_based_on_model(get_embedder_settings().model_name)

    for source_file in source_files:
        try:
            all_chunks.extend(chunk_file(source_file, encoding_name))
        except Exception as exc:
            logger.warning("Failed to chunk '%s': %s", source_file.relative_path, exc)

    logger.info(
        "Chunked %d file(s) → %d total chunk(s)",
        len(source_files),
        len(all_chunks),
    )
    return all_chunks


def _locate_chunk(
    chunk_text: str,
    file_lines: tuple[str, ...],
    search_from: int,
) -> tuple[int, int]:
    """Return the (start_line, end_line) of *chunk_text* within *file_lines*.

    Matches by finding the first line of the chunk in the file, starting from
    *search_from* (0-based index) to avoid false matches earlier in the file.
    Line numbers returned are 1-based.

    Falls back to (1, len(file_lines)) if the chunk cannot be located, which
    can happen for chunks that were modified by the splitter (e.g. whitespace
    normalisation).
    """
    chunk_lines = chunk_text.splitlines()
    if not chunk_lines:
        return 1, len(file_lines)

    first_line = chunk_lines[0].strip()
    n_file = len(file_lines)
    n_chunk = len(chunk_lines)

    for i in range(search_from, n_file):
        if file_lines[i].strip() == first_line:
            end = min(i + n_chunk - 1, n_file - 1)
            return i + 1, end + 1  # convert to 1-based

    logger.debug("Could not locate chunk start '%s…' — using file bounds", first_line[:40])
    return 1, n_file


def _get_encoding(encoding_name: str) -> tiktoken.Encoding:
    try:
        return tiktoken.get_encoding(encoding_name)
    except Exception as exc:
        raise ValueError(
            f"Unknown tiktoken encoding '{encoding_name}'. " "Common choices: 'cl100k_base', 'p50k_base'."
        ) from exc
