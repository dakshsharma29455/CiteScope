"""Ingest a local snapshot using one of the repository's YAML presets."""

import argparse
import sys
from pathlib import Path

import yaml

# Allow running this script directly from a source checkout.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rag_eval.config import Corpus, load_config
from rag_eval.ingest import ingest


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/configs/baseline.yaml"))
    parser.add_argument("--corpus", nargs=2, metavar=("NAME", "VERSION"))
    parser.add_argument(
        "--input", type=Path, help="HTML/Markdown file or directory (default: data/raw/NAME/VERSION)"
    )
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--run-chunk-key", help="Output filename without the .jsonl suffix")
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
        if args.corpus:
            config.corpus = Corpus(name=args.corpus[0], version=args.corpus[1])
        summary = ingest(
            config,
            input_path=args.input,
            output_dir=args.output_dir,
            run_chunk_key=args.run_chunk_key,
        )
    except (OSError, ValueError, yaml.YAMLError) as exc:
        parser.error(str(exc))
    print(f"Output: {summary.output_path}")
    print(f"Chunks: {summary.chunk_count}, avg tokens: {summary.avg_tokens:.2f}")
    print(f"Tables preserved: {summary.tables_preserved}")
    print(f"Code blocks preserved: {summary.code_blocks_preserved}")


if __name__ == "__main__":
    main()
