"""In-memory cosine search with swappable local embedding providers."""

from collections.abc import Sequence
from hashlib import blake2b
from typing import Protocol

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..schemas import Chunk
from ._common import Scored, document_text, local_model_dir, matching_indices, ranked
from .bm25 import tokenize


class EmbeddingProvider(Protocol):
    def embed(self, texts: Sequence[str]) -> ArrayLike:
        """Return one fixed-width vector per input, in order."""
        ...


class HashEmbedder:
    """Deterministic bag-of-words features for offline tests and smoke runs."""

    def __init__(self, dimensions: int = 1024) -> None:
        if dimensions <= 0:
            raise ValueError("dimensions must be positive")
        self.dimensions = dimensions

    def embed(self, texts: Sequence[str]) -> NDArray[np.float32]:
        vectors = np.zeros((len(texts), self.dimensions), dtype=np.float32)
        for row, text in enumerate(texts):
            for term in tokenize(text):
                digest = blake2b(term.encode("utf-8"), digest_size=8).digest()
                vectors[row, int.from_bytes(digest, "little") % self.dimensions] += 1
        return vectors


class SentenceTransformerEmbedder:
    def __init__(self, model_path: str | None) -> None:
        path = local_model_dir(model_path, "embedding_model")
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError("Install the 'models' extra for Sentence Transformers") from exc
        self.model = SentenceTransformer(path, local_files_only=True, device="cpu")

    def embed(self, texts: Sequence[str]) -> ArrayLike:
        return self.model.encode(list(texts), convert_to_numpy=True, show_progress_bar=False)


class DenseIndex:
    def __init__(
        self, chunks: Sequence[Chunk], provider: EmbeddingProvider | None = None
    ) -> None:
        self.chunks = tuple(chunks)
        self.provider = provider if provider is not None else HashEmbedder()
        if self.chunks:
            self.vectors = self._normalized([document_text(c) for c in self.chunks])
        else:
            self.vectors = np.empty((0, 0), dtype=np.float32)

    def _normalized(self, texts: Sequence[str]) -> NDArray[np.float32]:
        vectors = np.asarray(self.provider.embed(texts), dtype=np.float32)
        if vectors.ndim != 2 or len(vectors) != len(texts) or not vectors.shape[1]:
            raise ValueError("Expected one non-empty embedding vector per text")
        if not np.isfinite(vectors).all():
            raise ValueError("Embeddings must contain only finite numbers")
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors / np.where(norms == 0, 1, norms)

    def search(
        self,
        query: str,
        top_k: int = 5,
        *,
        version: str | None = None,
        heading_prefix: Sequence[str] | None = None,
        corpus: str | None = None,
    ) -> list[Scored]:
        indices = matching_indices(self.chunks, corpus, version, heading_prefix)
        if not indices or not query.strip() or top_k <= 0:
            return []
        vector = self._normalized([query])[0]
        if vector.size != self.vectors.shape[1]:
            raise ValueError("Query and document embedding dimensions differ")
        if not vector.any():
            return []
        # Avoid copying the entire matrix for an unfiltered search.
        vectors = self.vectors if len(indices) == len(self.chunks) else self.vectors[indices]
        scores = vectors @ vector
        hits = ((self.chunks[i].chunk_id, float(s)) for i, s in zip(indices, scores))
        return ranked(hits)[:top_k]
