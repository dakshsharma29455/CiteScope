"""Search a local JSONL snapshot with an experiment preset."""

import argparse
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rag_eval.config import load_config
from rag_eval.ingest import default_chunk_key
from rag_eval.retrieval import Retriever


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--query", required=True, help="Search text, e.g. --query=--reload")
    parser.add_argument("--version", help="Override the snapshot version and filter hits")
    parser.add_argument("--corpus", help="Override the corpus name")
    parser.add_argument("--chunks", type=Path, help="Override the processed JSONL path")
    parser.add_argument("--heading-prefix", help="Heading path such as Tutorial/Path Parameters")
    parser.add_argument("--top-k", type=int)
    args = parser.parse_args(argv)
    if args.top_k is not None and args.top_k <= 0:
        parser.error("--top-k must be positive")
    try:
        config = load_config(args.config)
        if args.corpus:
            config.corpus.name = args.corpus
        if args.version:
            config.corpus.version = args.version
        path = args.chunks or Path("data/processed") / f"{default_chunk_key(config)}.jsonl"
        if not path.is_file():
            parser.error(f"No chunks at {path}. Run scripts/ingest.py or supply --chunks.")
        retriever = Retriever.from_jsonl(config, path)
        hits = retriever.retrieve(
            args.query,
            top_k=args.top_k,
            version=args.version,
            heading_prefix=args.heading_prefix,
        )
    except (OSError, ValueError, ImportError, yaml.YAMLError) as exc:
        parser.error(str(exc))

    if not hits:
        print("No matching chunks.")
    for hit in hits:
        print(hit.model_dump_json())


if __name__ == "__main__":
    main()
