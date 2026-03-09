from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from explain_my_codebase.constants import (
    LOCAL_MAX_BATCH,
    LOCAL_MODEL,
    OPENAI_MAX_BATCH,
    OPENAI_MODEL,
    EmbedderBackend, CHUNK_TOKENS, OVERLAP_TOKENS, MIN_CHUNK_TOKENS,
)


class ChunkerSettings(BaseSettings):
    """Tunable parameters for the chunking pipeline.

    Attributes:
        chunk_tokens:     Target maximum tokens per chunk.
        overlap_tokens:   Tokens repeated at the start of each successive chunk
                          to preserve cross-boundary context.
        min_chunk_tokens: Chunks smaller than this are discarded as noise.
    """

    chunk_tokens: int = CHUNK_TOKENS
    overlap_tokens: int = OVERLAP_TOKENS
    min_chunk_tokens: int = MIN_CHUNK_TOKENS

    @model_validator(mode="after")
    def _overlap_smaller_than_chunk(self) -> "ChunkerSettings":
        if self.overlap_tokens >= self.chunk_tokens:
            raise ValueError(f"overlap_tokens ({self.overlap_tokens}) must be " f"< chunk_tokens ({self.chunk_tokens})")
        return self


class EmbedderSettings(BaseSettings):
    """Configuration for the embedding pipeline.

    Attributes:
        backend:       Which embedding backend to use.
        openai_model:  OpenAI model name (only used when backend=openai).
        local_model:   sentence-transformers model name (only used when
                       backend=local).
        batch_size:    How many chunks to embed per API / inference call.
                       Defaults are tuned per backend; override if needed.
        show_progress: Display a tqdm progress bar during embedding.
    """

    backend: EmbedderBackend = EmbedderBackend.LOCAL
    openai_model: str = OPENAI_MODEL
    local_model: str = LOCAL_MODEL
    batch_size: int | None = Field(default=None, ge=1)
    show_progress: bool = True

    def effective_batch_size(self) -> int:
        if self.batch_size is not None:
            return self.batch_size
        return OPENAI_MAX_BATCH if self.backend == EmbedderBackend.OPENAI else LOCAL_MAX_BATCH

    @property
    def model_name(self) -> str:
        if self.backend == EmbedderBackend.LOCAL:
            return self.local_model
        return self.openai_model


class ProjectSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_nested_delimiter="__",
    )

    openai_api_key: str | None = None
    embedder_settings: EmbedderSettings = EmbedderSettings()
    chunker_settings: ChunkerSettings = ChunkerSettings()


# ------------------------------------------------

_project_settings: ProjectSettings | None = None


def get_project_settings() -> ProjectSettings:
    global _project_settings
    if _project_settings is None:
        _project_settings = ProjectSettings()
    return _project_settings


def get_chunker_settings() -> ChunkerSettings:
    return get_project_settings().chunker_settings # type: ignore


def get_embedder_settings() -> EmbedderSettings:
    return get_project_settings().embedder_settings # type: ignore
