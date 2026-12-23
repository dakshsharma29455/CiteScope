"""Shared text, metadata filters and ordering for the first-stage indexes."""

from collections.abc import Iterable, Sequence
from pathlib import Path

from ..schemas import Chunk

Scored = tuple[str, float]


def document_text(chunk: Chunk) -> str:
    return "\n".join([*chunk.heading_path, chunk.content])


def matching_indices(
    chunks: Sequence[Chunk],
    corpus: str | None,
    version: str | None,
    heading_prefix: Sequence[str] | None,
) -> list[int]:
    """Match whole heading components from the root, ignoring case."""
    if isinstance(heading_prefix, str):
        heading_prefix = heading_prefix.split("/")
    prefix = [part.strip().casefold() for part in heading_prefix or ()]
    return [
        i
        for i, chunk in enumerate(chunks)
        if (corpus is None or chunk.corpus == corpus)
        and (version is None or chunk.version == version)
        and (not prefix or [p.casefold() for p in chunk.heading_path[:len(prefix)]] == prefix)
    ]


def ranked(scores: Iterable[Scored]) -> list[Scored]:
    return sorted(scores, key=lambda item: (-item[1], item[0]))


def local_model_dir(path: str | None, setting: str) -> str:
    if not path or not Path(path).is_dir():
        raise ValueError(f"Set retrieval.{setting} to a local model directory (got {path!r})")
    return str(Path(path).resolve())
