from explain_my_codebase.constants import EmbedderBackend
from explain_my_codebase.embedder.base_embedder import BaseEmbedder
from explain_my_codebase.embedder.local_embedder import LocalEmbedder
from explain_my_codebase.embedder.openai_embedder import OpenAIEmbedder
from settings import EmbedderSettings


def build_embedder(
    backend: str | EmbedderBackend,
    target_path: str,
    embedder_settings: EmbedderSettings,
) -> BaseEmbedder:
    """Construct and return the appropriate :class:`BaseEmbedder`.

    Args:
        backend: ``"openai"`` or ``"local"`` (case-insensitive).
        target_path: target repo path
        embedder_settings:  Optional :class:`EmbedderConfig`. If omitted, a default
                 config is created with the specified backend.

    Returns:
        A ready-to-use :class:`BaseEmbedder` instance.

    Raises:
        ValueError:       If *backend* is not a recognised value.
        ImportError:      If the required package for the backend is missing.
        EnvironmentError: If ``OPENAI_API_KEY`` is unset (openai backend only).

    Example::

        embedder = build_embedder("local")
        embedded = embedder.embed(chunks)
    """
    try:
        backend_enum = EmbedderBackend(str(backend).lower())
    except ValueError:
        valid = [b.value for b in EmbedderBackend]
        raise ValueError(f"Unknown backend '{backend}'. Valid options: {valid}")

    if backend_enum == EmbedderBackend.OPENAI:
        return OpenAIEmbedder(embedder_settings)
    else:
        return LocalEmbedder(target_path, embedder_settings)
