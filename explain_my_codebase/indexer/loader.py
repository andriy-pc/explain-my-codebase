"""
indexer/loader.py
~~~~~~~~~~~~~~~~~
File discovery and reading for the "Explain My Codebase" semantic search tool.

Responsibilities:
  - Walk a repository directory and find all supported source files
  - Read each file's content, handling encoding gracefully
  - Return structured SourceFile objects ready for the chunker

Supported extensions: .py  (others planned — see ROADMAP in README)
"""

import logging
from pathlib import Path

from explain_my_codebase.data_models import SourceFile

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".py"})

# Directories that are never useful to index — skip them unconditionally.
DEFAULT_EXCLUDE_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        "__pycache__",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".tox",
        "node_modules",
        ".venv",
        "venv",
        "env",
        ".env",
        "dist",
        "build",
        "site-packages",
        ".eggs",
        "*.egg-info",
        "migration",
        ".sql",
    }
)


def load_repository(
    root: str | Path,
    *,
    extensions: frozenset[str] | None = None,
    exclude_dirs: frozenset[str] | None = None,
    max_file_bytes: int = 1_000_000,  # 1 MB — skip minified / generated giants
) -> list[SourceFile]:
    """Walk *root* and return a :class:`SourceFile` for every supported file.

    Args:
        root:           Path to the repository root to index.
        extensions:     Set of file extensions to include (default:
                        :data:`SUPPORTED_EXTENSIONS`).
        exclude_dirs:   Additional directory names to skip on top of
                        :data:`DEFAULT_EXCLUDE_DIRS`.
        max_file_bytes: Files larger than this are silently skipped to avoid
                        loading auto-generated or binary-ish blobs.

    Returns:
        Sorted list of :class:`SourceFile` instances (sorted by relative path
        so output is deterministic across operating systems).

    Raises:
        FileNotFoundError: If *root* does not exist.
        NotADirectoryError: If *root* exists but is not a directory.
    """
    root = Path(root).resolve()
    _validate_path(root)

    effective_extensions = extensions or SUPPORTED_EXTENSIONS
    effective_excludes = DEFAULT_EXCLUDE_DIRS | (exclude_dirs or frozenset())

    discovered = _discover_files(root, effective_extensions, effective_excludes)
    logger.info("Discovered %d candidate file(s) under '%s'", len(discovered), root)

    source_files: list[SourceFile] = []
    skipped = 0

    for file_path in discovered:
        source_file = _read_file(file_path, root, max_file_bytes)
        if source_file is None:
            skipped += 1
            continue
        source_files.append(source_file)

    source_files.sort(key=lambda sf: sf.relative_path)

    logger.info(
        "Loaded %d file(s) — skipped %d (encoding errors, oversized, or empty)",
        len(source_files),
        skipped,
    )
    return source_files


def _validate_path(path: Path) -> None:
    """Raise informative errors for bad *root* values."""
    if not path.exists():
        raise FileNotFoundError(f"Repository root does not exist: '{path}'")
    if not path.is_dir():
        raise NotADirectoryError(f"Repository root must be a directory, got file: '{path}'")


def _discover_files(
    root: Path,
    extensions: frozenset[str],
    exclude_dirs: frozenset[str],
) -> list[Path]:
    """Recursively collect all files matching *extensions* under *root*.

    Directories whose *name* appears in *exclude_dirs* are pruned entirely,
    which prevents descending into e.g. ``.venv`` or ``__pycache__``.
    """
    results: list[Path] = []

    for item in root.rglob("*"):
        # Prune excluded directories — rglob yields them too, so we check
        # every path component against the exclusion set.
        if _is_excluded(item, root, exclude_dirs):
            continue

        if item.is_file() and item.suffix in extensions:
            results.append(item)

    return results


def _is_excluded(path: Path, root: Path, exclude_dirs: frozenset[str]) -> bool:
    """Return True if any component of *path* (relative to *root*) is excluded."""
    try:
        relative = path.relative_to(root)
    except ValueError:
        return False  # shouldn't happen, but be safe

    for part in relative.parts:
        if part in exclude_dirs:
            return True
    return False


def _read_file(
    file_path: Path,
    root: Path,
    max_file_bytes: int,
) -> SourceFile | None:
    """Read *file_path* from disk and return a :class:`SourceFile`, or None on failure."""
    size = file_path.stat().st_size

    if size == 0:
        logger.debug("Skipping empty file: '%s'", file_path)
        return None

    if size > max_file_bytes:
        logger.warning(
            "Skipping oversized file (%.1f KB > limit %.1f KB): '%s'",
            size / 1024,
            max_file_bytes / 1024,
            file_path,
        )
        return None

    try:
        content = file_path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        # Try a lenient fallback before giving up.
        try:
            content = file_path.read_text(encoding="latin-1")
            logger.debug("Fell back to latin-1 for '%s'", file_path)
        except Exception as exc:
            logger.warning("Skipping unreadable file '%s': %s", file_path, exc)
            return None
    except OSError as exc:
        logger.warning("Skipping unreadable file '%s': %s", file_path, exc)
        return None

    if not content.strip():
        logger.debug("Skipping whitespace-only file: '%s'", file_path)
        return None

    lines = tuple(content.splitlines(keepends=True))

    return SourceFile(
        path=file_path,
        relative_path=file_path.relative_to(root),
        content=content,
        lines=lines,
        size_bytes=size,
    )
