import json
import subprocess
import sys
from pathlib import Path

import pytest

from rag_eval.config import load_config
from rag_eval.eval.judge import LLMJudge, LexicalJudge
from rag_eval.eval.metrics import citation_validity_rate, macro_average, retrieval_metrics
from rag_eval.eval.reporting import compare, has_errors, write_report
from rag_eval.eval.runner import evaluate, load_cases
from rag_eval.llm import ExtractiveClient, FakeLLMClient
from rag_eval.retrieval import Retriever
from rag_eval.schemas import AnswerWithCitations, Chunk, Citation, EvalCase, EvalReport, RetrievalHit

ROOT = Path(__file__).resolve().parents[1]
PRESET = ROOT / "config/configs/hybrid.yaml"
VERSION = "0.115.0"


def hit(rank: int, url: str, heading: str = "Intro") -> RetrievalHit:
    chunk = Chunk(
        chunk_id=str(rank), corpus="fastapi", version=VERSION, doc_url=url,
        heading_path=["Guide", heading], content="Use Depends() to declare dependencies.",
    )
    return RetrievalHit(rank=rank, chunk=chunk, score=0.8, source="dense")


def case(key: str = "one") -> EvalCase:
    return EvalCase(
        id=key, question="How do I declare dependencies using Depends()?", version=VERSION,
        expected_doc_urls=["guide.md"], is_unanswerable=False,
    )


def test_section_match_deduplication_and_cutoff() -> None:
    row = case()
    row.expected_doc_urls = ["guide.md#query-parameters", "errors.md"]
    hits = [
        hit(1, "guide.md"), hit(2, "guide.md", "Query Parameters"),
        hit(3, "guide.md#query-parameters"), hit(4, "errors.md"),
    ]
    scores = retrieval_metrics(row, hits, 3)
    assert scores == {
        "recall_at_k": 0.5, "hit_rate_at_k": 1.0, "mrr_at_k": 0.5,
        "context_precision": 2 / 3,
    }
    assert retrieval_metrics(row, hits, 10)["context_precision"] == 0.75
    assert retrieval_metrics(row, hits, 4)["recall_at_k"] == 1
    assert not any(retrieval_metrics(row, [], 1).values())
    row.expected_chunk_ids = ["4"]
    assert retrieval_metrics(row, hits, 3)["hit_rate_at_k"] == 0
    assert retrieval_metrics(row, hits, 4)["mrr_at_k"] == 0.25
    hits[-1].chunk.version = "other"
    assert retrieval_metrics(row, hits, 4)["hit_rate_at_k"] == 0


def test_macro_excludes_inapplicable_rows_but_counts_misses() -> None:
    rows = [
        retrieval_metrics(case(), [hit(1, "guide.md")], 1),
        retrieval_metrics(case(), [], 1),
        {"recall_at_k": None, "abstention_accuracy": 1.0},
    ]
    macro, counts = macro_average(rows)
    assert macro["recall_at_k"] == 0.5 and counts["recall_at_k"] == 2
    assert macro["abstention_accuracy"] == 1 and macro["faithfulness"] is None


def test_citation_rate_checks_orphans_links_and_quotes() -> None:
    chunk = hit(1, "guide.md").chunk
    citation = Citation(
        marker="[C1]", chunk_id=chunk.chunk_id, doc_url=chunk.doc_url,
        heading_path=chunk.heading_path, quote="Depends()",
    )
    answer = AnswerWithCitations(abstained=False, answer="Facts [C1] [C2].", citations=[citation])
    assert citation_validity_rate(answer, [chunk]) == 0.5
    citation.quote = "unsupported"
    assert citation_validity_rate(answer, [chunk]) == 0
    answer.citations = []
    assert citation_validity_rate(answer, [chunk]) == 0


def test_golden_dataset_validation(tmp_path: Path) -> None:
    path = tmp_path / "qa.jsonl"
    path.write_text((case().model_dump_json() + "\n") * 2, encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate id"):
        load_cases(path)
    path.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="line 1"):
        load_cases(path)


def test_judge_audit_wrong_version_and_report(tmp_path: Path) -> None:
    normal, wrong = case(), case("wrong")
    normal.human_audit_score = 0.8
    wrong.version = "old"
    judge = FakeLLMClient('{"faithfulness":0.9,"answer_relevance":0.75,"reason":"Supported"}')
    retriever = Retriever(load_config(PRESET), [hit(1, "guide.md").chunk])
    report = evaluate(
        [normal, wrong], retriever, ExtractiveClient(), LLMJudge(judge), config_name="hybrid"
    )
    assert len(judge.calls) == 1
    assert "human_audit_score" not in judge.calls[0][1]
    assert report.metrics["faithfulness"] == 0.9
    assert report.metrics["abstention_accuracy"] == 1
    assert report.metric_counts["hit_rate_at_k"] == 1
    assert report.cases[1].answer.abstained
    assert report.cases[0].human_audit_score == 0.8
    folder = write_report(report, tmp_path)
    assert EvalReport.model_validate_json((folder / "report.json").read_bytes()) == report
    assert "Human audit" in (folder / "results.md").read_text(encoding="utf-8")
    broken = evaluate(
        [normal], retriever, ExtractiveClient(),
        LLMJudge(FakeLLMClient('{"faithfulness":8,"answer_relevance":1}')),
        config_name="hybrid",
    )
    assert has_errors(broken) and broken.metrics["faithfulness"] is None
    assert "judge_error" in broken.cases[0].failures


def test_validation_failures_survive_safe_refusal() -> None:
    retriever = Retriever(load_config(PRESET), [hit(1, "guide.md").chunk])
    fake = FakeLLMClient('{"abstained":false,"answer":"Claim [C1].","citations":[]}')
    report = evaluate([case()], retriever, fake, LexicalJudge(), config_name="hybrid")
    assert report.cases[0].answer.abstained
    assert set(report.cases[0].failures) == {"generation", "citations"}
    assert report.metrics["citation_validity_rate"] == 0


def test_cli_ablations_and_ci_thresholds(tmp_path: Path) -> None:
    def run(*args: object) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-B", *map(str, args)], cwd=ROOT,
            capture_output=True, encoding="utf-8",
        )

    smoke = run("scripts/run_ablations.py", "--smoke", "--runs-dir", tmp_path)
    assert smoke.returncode == 0, smoke.stderr
    [table] = tmp_path.glob("*_ablations.md")
    assert "SmokeOverlapReranker" in table.read_text(encoding="utf-8")
    files = list(tmp_path.glob("*/report.json"))
    assert len(files) == 4
    assert all(f.with_name("results.md").is_file() for f in files)
    assert len({json.loads(f.read_bytes())["dataset_hash"] for f in files}) == 1
    [baseline] = tmp_path.glob("*_baseline/report.json")
    [hybrid] = tmp_path.glob("*_hybrid/report.json")
    drop = run("evals/compare.py", hybrid, baseline, "--threshold", "recall_at_k=0.05")
    assert drop.returncode == 1 and "FAIL" in drop.stdout and "`query`" in drop.stdout
    equal = run("evals/compare.py", hybrid, baseline, "--threshold", "recall_at_k=0.5")
    assert equal.returncode == 0, equal.stderr
    improved = run("evals/compare.py", baseline, hybrid, "--max-drop", "0")
    assert improved.returncode == 0 and "`path`" in improved.stdout.split("Newly fixed")[1]
    before = EvalReport.model_validate_json(hybrid.read_bytes())
    after = before.model_copy(update={"k": 8})
    with pytest.raises(ValueError, match="dataset and K"):
        compare(before, after, {})

    single = run(
        "evals/run_eval.py", "--config", PRESET, "--smoke", "--k", 1,
        "--runs-dir", tmp_path / "single",
    )
    assert single.returncode == 0, single.stderr
    [path] = (tmp_path / "single").glob("*/report.json")
    assert json.loads(path.read_bytes())["k"] == 1
