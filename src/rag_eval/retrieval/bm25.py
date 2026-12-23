"""Sparse Okapi BM25 with a positive IDF for small documentation snapshots."""

import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from math import log1p

from ..schemas import Chunk
from ._common import Scored, document_text, matching_indices, ranked

# Keep names like foo_bar, app.state, x-api-key, .env, -v and --reload intact.
_TERM = re.compile(r"(?:--?|\.)?\w+(?:[.-]\w+)*|(?<!\w)[.-](?!\w)")


def tokenize(text: str) -> list[str]:
    return _TERM.findall(text.casefold())


class BM25Index:
    def __init__(self, chunks: Sequence[Chunk]) -> None:
        self.chunks = tuple(chunks)
        docs = [Counter(tokenize(document_text(chunk))) for chunk in self.chunks]
        df = Counter(term for doc in docs for term in doc)
        avg_len = sum(doc.total() for doc in docs) / max(1, len(docs))
        self.postings: dict[str, list[tuple[int, float]]] = defaultdict(list)
        k1, b = 1.5, 0.75
        for i, doc in enumerate(docs):
            norm = k1 * (1 - b + b * doc.total() / (avg_len or 1))
            for term, tf in doc.items():
                idf = log1p((len(docs) - df[term] + 0.5) / (df[term] + 0.5))
                self.postings[term].append((i, idf * tf * (k1 + 1) / (tf + norm)))

    def search(
        self,
        query: str,
        top_k: int = 5,
        *,
        version: str | None = None,
        heading_prefix: Sequence[str] | None = None,
        corpus: str | None = None,
    ) -> list[Scored]:
        allowed = None
        if corpus is not None or version is not None or heading_prefix:
            allowed = set(matching_indices(self.chunks, corpus, version, heading_prefix))
        scores: dict[int, float] = defaultdict(float)
        for term in tokenize(query):
            for i, weight in self.postings.get(term, ()):
                if allowed is None or i in allowed:
                    scores[i] += weight
        hits = ((self.chunks[i].chunk_id, score) for i, score in scores.items())
        return ranked(hits)[:max(0, top_k)]
