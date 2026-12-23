import json
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from rag_eval.config import Retrieval, load_config
from rag_eval.ingest import ingest
from rag_eval.retrieval import Retriever
from rag_eval.retrieval.bm25 import BM25Index, tokenize
from rag_eval.retrieval.dense import DenseIndex, HashEmbedder
from rag_eval.retrieval.fusion import rrf
from rag_eval.retrieval.reranker import rerank
from rag_eval.schemas import Chunk

ROOT = Path(__file__).resolve().parents[1]
PRESETS = ROOT / "config" / "configs"


def chunk(key: str, text: str, version: str = "0.115.0", *headings: str) -> Chunk:
    return Chunk(
        chunk_id=key, content=text, version=version, corpus="fastapi",
        doc_url=f"{key}.md", heading_path=list(headings),
    )


def test_technical_terms_and_sparse_ranking() -> None:
    terms = "api.get_user user_id .env x-api-key --no-cache -v 404 0.115.0 _ . -"
    assert tokenize(terms) == terms.split()
    docs = [chunk("a", "get user cache 400"), chunk("b", "api.get_user --cache 404")]
    index = BM25Index(docs)
    for query in ("api.get_user", "--cache", "404"):
        [(key, score)] = index.search(query, top_k=1)
        assert key == "b" and score > 0
    assert index.search("--unknown") == []
    assert BM25Index([]).search("term") == []
    assert BM25Index([docs[0]]).search("cache")[0][1] > 0


def test_hash_embeddings_and_tie_order_are_reproducible() -> None:
    texts = ["one", "two", "one"]
    assert np.array_equal(HashEmbedder().embed(texts), HashEmbedder().embed(texts))
    docs = [chunk("b", "one"), chunk("a", "one")]
    assert DenseIndex(docs).search("one") == [("a", 1.0), ("b", 1.0)]
    assert DenseIndex([]).search("one") == []
    assert DenseIndex(docs).search("") == []


class FixedVectors:
    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        vectors = {"query": [5, 0], "large": [9, 12], "aligned": [1, 0]}
        return [vectors[text] for text in texts]


def test_cosine_and_provider_injection() -> None:
    docs = [chunk("a", "large"), chunk("b", "aligned")]
    config = load_config(PRESETS / "baseline.yaml")
    hits = Retriever(config, docs, embedder=FixedVectors()).retrieve("query")
    assert [h.chunk.chunk_id for h in hits] == ["b", "a"]
    assert [h.score for h in hits] == pytest.approx([1, 0.6])
    assert all(h.source == "dense" and h.source_scores == {"dense": h.score} for h in hits)


@pytest.mark.parametrize("preset", ["structure", "hybrid"])
def test_filters_applied_before_top_k(preset: str) -> None:
    docs = [
        chunk("old", "port port port", "old", "Tutorial", "CLI"),
        chunk("wrong", "port port port", "0.115.0", "Tutorial", "Options"),
        chunk("other", "port port port", "0.115.0", "Tutorial", "CLI"),
        chunk("target", "choose the port", "0.115.0", "Tutorial", "CLI", "Flags"),
    ]
    docs[2].corpus = "postgresql"
    config = load_config(PRESETS / f"{preset}.yaml")
    config.retrieval.top_k = config.retrieval.candidate_k = 1
    config.retrieval.heading_prefix = ["tutorial", "cli"]
    retriever = Retriever(config, docs)
    [hit] = retriever.retrieve("port")
    assert hit.chunk.chunk_id == "target"
    assert retriever.retrieve("port", version="old")[0].chunk.chunk_id == "old"
    assert retriever.retrieve("port", heading_prefix="Tutorial/Options")[0].chunk.chunk_id == "wrong"
    assert retriever.retrieve("port", version="missing") == []
    if preset == "hybrid":
        assert set(hit.source_scores) == {"bm25", "dense", "rrf"}


def test_rrf_uses_one_based_ranks_and_counts_each_list_once() -> None:
    sparse = [("a", 10.0), ("b", 9.0), ("b", 8.0)]
    dense = [("b", 0.4), ("c", 0.3)]
    fused = rrf(sparse, dense, rrf_k=2)
    assert [key for key, _ in fused] == ["b", "a", "c"]
    assert [score for _, score in fused] == pytest.approx([1 / 4 + 1 / 3, 1 / 3, 1 / 4])


def test_reranker_rescores_fused_pool_before_final_cut() -> None:
    docs = [chunk("a", "term"), chunk("b", "term second"), chunk("c", "other")]
    config = load_config(PRESETS / "hybrid_rerank.yaml")
    config.retrieval.candidate_k = 2
    config.retrieval.top_k = 1
    config.retrieval.rrf_k = 10
    scorer = Mock()
    scorer.score.return_value = [0.1, 0.9]
    [hit] = Retriever(config, docs, reranker=scorer).retrieve("term")
    scorer.score.assert_called_once_with("term", ["term", "term second"])
    assert (hit.chunk.chunk_id, hit.rank, hit.source, hit.score) == ("b", 1, "rerank", 0.9)
    assert set(hit.source_scores) == {"bm25", "dense", "rrf", "rerank"}
    assert hit.source_scores["rrf"] == pytest.approx(2 / 12)
    assert hit.source_scores["rerank"] == hit.score
    scorer.score.return_value = [0.9]
    with pytest.raises(ValueError, match="one finite score"):
        Retriever(config, docs, reranker=scorer).retrieve("term")


def test_disabled_reranker_and_bm25_only() -> None:
    docs = [chunk("a", "term"), chunk("b", "term second")]
    config = load_config(PRESETS / "hybrid.yaml")
    scorer = Mock()
    hits = Retriever(config, docs, reranker=scorer).retrieve("term")
    assert [h.rank for h in hits] == [1, 2]
    assert all(h.source == "rrf" and h.score == h.source_scores["rrf"] for h in hits)
    scorer.score.assert_not_called()
    candidates = [("b", 0.5), ("a", 0.5)]
    assert rerank("term", candidates, {}, None) == candidates
    config.retrieval = Retrieval(methods=["bm25"])
    [hit] = Retriever(config, docs).retrieve("second")
    assert hit.source == "bm25" and hit.chunk.chunk_id == "b"


def test_local_model_adapters(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    encoder, cross_encoder = Mock(), Mock()
    encoder.return_value.encode.return_value = np.array([[1.0, 0.0]])
    cross_encoder.return_value.predict.return_value = np.array([0.75])
    monkeypatch.setitem(
        sys.modules, "sentence_transformers",
        SimpleNamespace(SentenceTransformer=encoder, CrossEncoder=cross_encoder),
    )
    config = load_config(PRESETS / "hybrid_rerank.yaml")
    config.retrieval.embedding_provider = "sentence_transformers"
    config.retrieval.embedding_model = config.retrieval.reranker_model = str(tmp_path)
    [hit] = Retriever(config, [chunk("a", "body")]).retrieve("query")
    for constructor in (encoder, cross_encoder):
        constructor.assert_called_once_with(str(tmp_path.resolve()), local_files_only=True, device="cpu")
    cross_encoder.return_value.predict.assert_called_once_with(
        [("query", "body")], show_progress_bar=False
    )
    assert hit.score == 0.75


def test_cli_finds_ingested_version(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    preset = PRESETS / "hybrid.yaml"
    config = load_config(preset)
    config.corpus.version = "v2"
    snapshot = tmp_path / "guide.md"
    snapshot.write_text("# CLI\nUse --reload.\n# Other\nExamples.", encoding="utf-8")
    ingest(config, input_path=snapshot)
    run = subprocess.run(
        [sys.executable, "-B", str(ROOT / "scripts/retrieve.py"), "--config", str(preset),
         "--version", "v2", "--query", "use --reload", "--heading-prefix", "CLI"],
        capture_output=True, text=True, check=True,
    )
    hit = json.loads(run.stdout)
    assert hit["rank"] == 1 and hit["source"] == "rrf"
    assert hit["chunk"]["version"] == "v2"
    assert hit["chunk"]["heading_path"] == ["CLI"]
