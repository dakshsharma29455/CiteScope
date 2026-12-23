"""Reciprocal rank fusion of one-based rankings."""

from collections import defaultdict
from collections.abc import Sequence

from ._common import Scored, ranked


def rrf(*rankings: Sequence[Scored], rrf_k: int = 60) -> list[Scored]:
    if rrf_k < 0:
        raise ValueError("rrf_k must be non-negative")
    scores: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        ids = dict.fromkeys(chunk_id for chunk_id, _ in ranking)
        for rank, chunk_id in enumerate(ids, start=1):
            scores[chunk_id] += 1.0 / (rrf_k + rank)
    return ranked(scores.items())
