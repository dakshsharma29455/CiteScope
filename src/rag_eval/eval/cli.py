"""Common command-line options for one experiment or all four presets."""

import argparse
from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from ..config import load_config
from ..ingest import default_chunk_key, ingest
from ..llm import make_client
from ..retrieval import Retriever
from ..retrieval.bm25 import tokenize
from ..schemas import EvalReport
from .judge import Judge, LexicalJudge, LLMJudge
from .reporting import ablation_table, has_errors, write_report
from .runner import evaluate, load_cases, timestamp

PRESETS = ("baseline", "structure", "hybrid", "hybrid_rerank")


class SmokeOverlapReranker:
    """Offline pipeline exercise only. No cross-encoder weights are used."""

    def score(self, query: str, documents: Sequence[str]) -> list[float]:
        terms = set(tokenize(query))
        return [len(terms.intersection(tokenize(doc))) / max(1, len(terms)) for doc in documents]


def _judge(args: argparse.Namespace) -> Judge | None:
    if args.judge == "none":
        return None
    if args.judge == "lexical":
        return LexicalJudge()
    return LLMJudge(make_client(args.judge, args.judge_model, args.judge_base_url))


def run(args: argparse.Namespace, paths: Sequence[Path]) -> list[EvalReport]:
    cases = load_cases(args.dataset)
    client = make_client(args.provider, args.model, args.base_url)
    judge = _judge(args)
    reports = []
    source = args.input
    if args.smoke:
        source = source or Path("evals/fixtures/fastapi")
        print("Smoke test. The rerank preset uses token overlap without model weights.")
    with TemporaryDirectory() as scratch:
        for path in paths:
            config = load_config(path)
            chunks = getattr(args, "chunks", None)
            if chunks is None:
                chunks = Path("data/processed") / f"{default_chunk_key(config)}.jsonl"
                if source is not None or not chunks.is_file():
                    chunks = ingest(
                        config, input_path=source, output_dir=Path(scratch)
                    ).output_path
            reranker = SmokeOverlapReranker() if args.smoke else None
            retriever = Retriever.from_jsonl(config, chunks, reranker=reranker)
            report = evaluate(
                cases, retriever, client, judge, config_name=path.stem, k=args.k
            )
            report.smoke_test = args.smoke
            print(write_report(report, args.runs_dir) / "report.json")
            reports.append(report)
    return reports


def main(*, ablations: bool = False) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--input", type=Path, help="Re-ingest a local snapshot in a temporary directory")
    if ablations:
        parser.add_argument("--configs-dir", type=Path, default=Path("config/configs"))
    else:
        parser.add_argument("--config", type=Path, required=True)
        source.add_argument("--chunks", type=Path, help="Use an existing JSONL file")
    parser.add_argument("--dataset", type=Path, default=Path("evals/golden_qa.jsonl"))
    parser.add_argument("--runs-dir", type=Path, default=Path("evals/runs"))
    parser.add_argument("--k", "--top-k", type=int, help="Override retrieval cutoff")
    parser.add_argument("--smoke", action="store_true", help="Use sample docs and a toy reranker")
    providers = ("local", "openai", "gemini")
    parser.add_argument("--provider", choices=("extractive", *providers), default="extractive")
    parser.add_argument("--model")
    parser.add_argument("--base-url")
    parser.add_argument("--judge", choices=("lexical", "none", *providers), default="lexical")
    parser.add_argument("--judge-model")
    parser.add_argument("--judge-base-url")
    args = parser.parse_args()
    paths = (
        [args.configs_dir / f"{name}.yaml" for name in PRESETS]
        if ablations else [args.config]
    )
    try:
        reports = run(args, paths)
        if ablations:
            combined = args.runs_dir / f"{timestamp()}_ablations.md"
            table = ablation_table(reports)
            combined.write_text(table, encoding="utf-8")
            print(table, combined)
    except (OSError, ValueError, ImportError, yaml.YAMLError) as exc:
        parser.error(str(exc))
    return int(any(has_errors(r) for r in reports))
