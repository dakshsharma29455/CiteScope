"""Compare two reports. Delta is candidate minus reference on a 0–1 scale."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rag_eval.eval.metrics import METRICS
from rag_eval.eval.reporting import compare
from rag_eval.schemas import EvalReport


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--max-drop", type=float, help="Allowed drop for all scored metrics")
    parser.add_argument(
        "--threshold", action="append", default=[], metavar="METRIC=DROP",
        help=f"Override an allowed drop. Repeatable. Metrics include {', '.join(METRICS)}",
    )
    args = parser.parse_args()
    limits = dict.fromkeys(METRICS, args.max_drop) if args.max_drop is not None else {}
    try:
        for spec in args.threshold:
            name, value = spec.split("=", 1)
            limits[name] = float(value)
        before = EvalReport.model_validate_json(args.reference.read_bytes())
        after = EvalReport.model_validate_json(args.candidate.read_bytes())
        table, failed = compare(before, after, limits)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(table)
    return int(failed)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
