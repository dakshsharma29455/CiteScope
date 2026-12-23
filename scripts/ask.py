"""Answer from a processed documentation snapshot with verified citations."""

import argparse
import sys
from pathlib import Path

import httpx
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rag_eval.config import Generation, load_config
from rag_eval.generate import generate_answer, refuse
from rag_eval.ingest import default_chunk_key
from rag_eval.llm import make_client
from rag_eval.retrieval import Retriever


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--query", "--question", required=True)
    parser.add_argument("--corpus")
    parser.add_argument("--version", help="Version required for both retrieval and generation")
    parser.add_argument("--api", help="Require evidence for this API name or symbol")
    parser.add_argument("--chunks", type=Path, help="Override the processed JSONL path")
    parser.add_argument("--heading-prefix")
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--min-similarity", type=float)
    parser.add_argument("--min-rerank", type=float)
    parser.add_argument(
        "--provider", choices=["extractive", "local", "openai", "gemini"],
        default="extractive", help="Defaults to offline passage extraction",
    )
    parser.add_argument("--model", help="Model ID for the selected server")
    parser.add_argument("--base-url", help="OpenAI-compatible API root including /v1")
    args = parser.parse_args(argv)
    if args.top_k is not None and args.top_k <= 0:
        parser.error("--top-k must be positive")
    try:
        config = load_config(args.config)
        if args.corpus:
            config.corpus.name = args.corpus
        if args.version:
            config.corpus.version = args.version
        thresholds = config.generation.model_dump()
        for name in thresholds:
            if getattr(args, name) is not None:
                thresholds[name] = getattr(args, name)
        settings = Generation.model_validate(thresholds)
        path = args.chunks or Path("data/processed") / f"{default_chunk_key(config)}.jsonl"
        if not path.is_file():
            result = refuse(f"No processed snapshot found at {path}.")
        else:
            retriever = Retriever.from_jsonl(config, path)
            hits = retriever.retrieve(
                args.query, top_k=args.top_k, version=config.corpus.version,
                heading_prefix=args.heading_prefix,
            )
            result = generate_answer(
                args.query, hits, make_client(args.provider, args.model, args.base_url),
                corpus=config.corpus.name,
                version=config.corpus.version, api=args.api, settings=settings,
            )
    except (OSError, ValueError, ImportError, yaml.YAMLError, httpx.HTTPError) as exc:
        parser.error(str(exc))
    print(result.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
