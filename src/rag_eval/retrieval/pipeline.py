"""Build first-stage indexes once and retrieve ranked, attributable hits."""

from collections.abc import Iterable, Sequence
from pathlib import Path

from ..config import Config
from ..schemas import Chunk, RetrievalHit, RetrievalSource
from ._common import Scored
from .bm25 import BM25Index
from .dense import DenseIndex, EmbeddingProvider, SentenceTransformerEmbedder
from .fusion import rrf
from .reranker import CrossEncoderReranker, Reranker, rerank


class Retriever:
    def __init__(
        self,
        config: Config,
        chunks: Iterable[Chunk],
        *,
        embedder: EmbeddingProvider | None = None,
        reranker: Reranker | None = None,
    ) -> None:
        self.config = config.model_copy(deep=True)
        settings = self.config.retrieval
        self.chunks: dict[str, Chunk] = {}
        for chunk in chunks:
            if chunk.chunk_id in self.chunks:
                raise ValueError(f"Duplicate chunk_id: {chunk.chunk_id}")
            self.chunks[chunk.chunk_id] = chunk

        documents = tuple(self.chunks.values())
        self.indexes: dict[RetrievalSource, BM25Index | DenseIndex] = {}
        if "bm25" in settings.methods:
            self.indexes["bm25"] = BM25Index(documents)
        if "dense" in settings.methods:
            if embedder is None and settings.embedding_provider == "sentence_transformers":
                embedder = SentenceTransformerEmbedder(settings.embedding_model)
            self.indexes["dense"] = DenseIndex(documents, embedder)

        self.reranker: Reranker | None = None
        if settings.reranker == "cross_encoder":
            if reranker is None:
                reranker = CrossEncoderReranker(settings.reranker_model)
            self.reranker = reranker

    @classmethod
    def from_jsonl(
        cls,
        config: Config,
        path: str | Path,
        *,
        embedder: EmbeddingProvider | None = None,
        reranker: Reranker | None = None,
    ) -> "Retriever":
        with Path(path).open(encoding="utf-8") as stream:
            chunks = (Chunk.model_validate_json(line) for line in stream if line.strip())
            return cls(config, chunks, embedder=embedder, reranker=reranker)

    def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
        version: str | None = None,
        heading_prefix: Sequence[str] | None = None,
    ) -> list[RetrievalHit]:
        settings = self.config.retrieval
        limit = settings.top_k if top_k is None else top_k
        if not query.strip() or limit <= 0:
            return []
        pool_size = max(limit, settings.candidate_k)
        if version is None and "version" in settings.filter_by:
            version = self.config.corpus.version
        corpus = self.config.corpus.name if "corpus" in settings.filter_by else None
        if heading_prefix is None:
            heading_prefix = settings.heading_prefix

        rankings: dict[RetrievalSource, list[Scored]] = {}
        for method, index in self.indexes.items():
            rankings[method] = index.search(
                query,
                pool_size,
                corpus=corpus,
                version=version,
                heading_prefix=heading_prefix,
            )
        source: RetrievalSource = settings.methods[0]
        if settings.fusion == "rrf":
            source = "rrf"
            rankings[source] = rrf(*rankings.values(), rrf_k=settings.rrf_k)[:pool_size]
        candidates = rankings[source]
        results = rerank(query, candidates, self.chunks, self.reranker)
        if self.reranker is not None:
            source = "rerank"
            rankings[source] = results

        scores = {stage: dict(ranking) for stage, ranking in rankings.items()}
        return [
            RetrievalHit(
                chunk=self.chunks[key],
                rank=rank,
                score=score,
                source=source,
                source_scores={
                    stage: values[key] for stage, values in scores.items() if key in values
                },
            )
            for rank, (key, score) in enumerate(results[:limit], start=1)
        ]
