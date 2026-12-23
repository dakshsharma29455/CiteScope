"""Optional pairwise scoring of the first-stage candidate pool."""

from collections.abc import Mapping, Sequence
from math import isfinite
from typing import Protocol

import numpy as np

from ..schemas import Chunk
from ._common import Scored, document_text, local_model_dir


class Reranker(Protocol):
    def score(self, query: str, documents: Sequence[str]) -> Sequence[float]:
        """Return one relevance score per document, in input order."""
        ...


class CrossEncoderReranker:
    def __init__(self, model_path: str | None) -> None:
        path = local_model_dir(model_path, "reranker_model")
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise ImportError("Install the 'models' extra for cross-encoder reranking") from exc
        self.model = CrossEncoder(path, local_files_only=True, device="cpu")

    def score(self, query: str, documents: Sequence[str]) -> list[float]:
        pairs = [(query, text) for text in documents]
        values = self.model.predict(pairs, show_progress_bar=False)
        return np.asarray(values, dtype=float).reshape(-1).tolist()


def rerank(
    query: str,
    candidates: list[Scored],
    chunks: Mapping[str, Chunk],
    reranker: Reranker | None,
) -> list[Scored]:
    if reranker is None or not candidates:
        return candidates
    texts = [document_text(chunks[key]) for key, _ in candidates]
    scores = reranker.score(query, texts)
    if len(scores) != len(candidates) or not all(isfinite(s) for s in scores):
        raise ValueError("Reranker must return one finite score per candidate")
    rescored = [(key, float(score)) for (key, _), score in zip(candidates, scores)]
    # Stable sorting keeps the previous order when the reranker gives equal scores.
    return sorted(rescored, key=lambda item: item[1], reverse=True)
