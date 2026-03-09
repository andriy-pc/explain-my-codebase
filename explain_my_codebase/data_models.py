from pathlib import Path

import numpy as np
from pydantic import BaseModel, Field, model_validator


class SourceFile(BaseModel):
    """A single source file loaded from disk, ready to be chunked.

    Attributes:
        path:         Absolute path to the file on disk.
        relative_path: Path relative to the root directory that was indexed.
                       This is what gets shown in query results.
        content:      Full UTF-8 text of the file.
        lines:        The content pre-split into lines, for fast line-range
                      look-ups by the chunker.
        size_bytes:   Raw file size in bytes (for logging / stats).
    """

    path: Path
    relative_path: Path
    content: str
    lines: tuple[str, ...]
    size_bytes: int

    @property
    def line_count(self) -> int:
        return len(self.lines)

    def __str__(self) -> str:
        return str(self.relative_path)


class CodeChunk(BaseModel):
    """A single chunk of source code, ready to be embedded.

    Attributes:
        chunk_id:      Stable unique identifier: ``<relative_path>:<start_line>``.
        source_path:   Absolute path to the originating file (string for JSON
                       serialisability).
        relative_path: Path relative to the repo root — shown in query results.
        content:       Raw source text of this chunk.
        start_line:    1-based line number where this chunk begins in the file.
        end_line:      1-based line number where this chunk ends (inclusive).
        token_count:   Number of tokens in *content* as counted by tiktoken.
    """

    chunk_id: str = Field(description="Unique identifier: '<relative_path>:<start_line>'")
    source_path: str = Field(description="Absolute path to the source file")
    relative_path: str = Field(description="Repo-root-relative path shown in results")
    content: str = Field(description="Raw source text of the chunk")
    start_line: int = Field(ge=1, description="1-based start line in the source file")
    end_line: int = Field(ge=1, description="1-based end line in the source file (inclusive)")
    token_count: int = Field(ge=0, description="tiktoken token count of content")

    @model_validator(mode="after")
    def _end_after_start(self) -> "CodeChunk":
        if self.end_line < self.start_line:
            raise ValueError(f"end_line ({self.end_line}) must be >= start_line ({self.start_line})")
        return self

    def __str__(self) -> str:
        return f"{self.relative_path}  lines {self.start_line}–{self.end_line}" f"  ({self.token_count} tokens)"


class EmbeddedChunk(BaseModel):
    """A :class:`~indexer.chunker.CodeChunk` paired with its embedding vector.

    Attributes:
        chunk:     The originating CodeChunk (metadata + source text).
        embedding: The dense embedding vector as a plain Python list of floats.
                   Stored as a list rather than np.ndarray so the model remains
                   JSON-serialisable for the FAISS metadata store.
    """

    vector_id: int | None = None
    chunk: CodeChunk
    embedding: list[float] = Field(repr=False)

    @model_validator(mode="after")
    def _embedding_not_empty(self) -> "EmbeddedChunk":
        if not self.embedding:
            raise ValueError("embedding must not be empty")
        return self

    @property
    def vector(self) -> np.ndarray:
        """Return the embedding as a float32 numpy array (for FAISS)."""
        return np.array([self.embedding], dtype=np.float32)

    def __str__(self) -> str:
        return f"EmbeddedChunk({self.chunk.chunk_id}, dim={len(self.embedding)})"


class EmbeddingMetadataModel(BaseModel):
    vector_id: int
    chunk_id: str
    source_path: str
    relative_path: str
    content: str
    start_line: int
    end_line: int
    token_count: int

    def user_friendly_formatting(self) -> str:
        return f"\n- source_path: {self.source_path}\n- relative_path: {self.relative_path}\n- start_line: {self.start_line}\n- end_line: {self.end_line}\n- content: \n```\t\n{self.content}\n```"
