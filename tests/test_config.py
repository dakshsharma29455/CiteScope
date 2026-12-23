import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from rag_eval.config import FixedChunks, Retrieval, load_config, main

PRESETS = Path(__file__).resolve().parents[1] / "config" / "configs"


def test_baseline() -> None:
    config = load_config(PRESETS / "baseline.yaml")
    assert config.corpus.name == "fastapi"
    assert isinstance(config.chunking, FixedChunks)
    assert config.chunking.max_tokens == 512
    assert config.chunking.overlap_tokens == 64
    assert config.retrieval == Retrieval(methods=["dense"])


@pytest.mark.parametrize("name", ["structure", "hybrid", "hybrid_rerank"])
def test_section_presets(name: str) -> None:
    config = load_config(PRESETS / f"{name}.yaml")
    assert config.chunking.strategy == "structure"
    retrieval = config.retrieval
    assert retrieval.filter_by == ["corpus", "version"]
    hybrid = name.startswith("hybrid")
    assert retrieval.methods == (["bm25", "dense"] if hybrid else ["dense"])
    assert retrieval.fusion == ("rrf" if hybrid else None)
    assert retrieval.reranker == ("cross_encoder" if name == "hybrid_rerank" else None)


def test_corpus_override(capsys: pytest.CaptureFixture[str]) -> None:
    main([str(PRESETS / "baseline.yaml"), "--corpus", "postgresql", "16"])
    assert json.loads(capsys.readouterr().out)["corpus"] == {
        "name": "postgresql",
        "version": "16",
    }


def test_hybrid_requires_fusion() -> None:
    with pytest.raises(ValidationError, match="RRF"):
        Retrieval(methods=["bm25", "dense"])
