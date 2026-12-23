"""Markdown and machine-readable reports for single and paired experiments."""

from collections.abc import Sequence
from pathlib import Path

from ..schemas import EvalReport
from .metrics import METRICS


def _title(name: str, k: int) -> str:
    names = {
        "recall_at_k": f"Recall@{k}",
        "hit_rate_at_k": f"Hit rate@{k}",
        "mrr_at_k": f"MRR@{k}",
    }
    return names.get(name, name.replace("_", " ").capitalize())


def _cell(text: str) -> str:
    return " ".join(text.split()).replace("|", "\\|")


def _value(number: float | None) -> str:
    return "—" if number is None else f"{number:.4f}"


def _row(values: Sequence[str]) -> str:
    return "| " + " | ".join(_cell(s) for s in values) + " |"


def _methods(report: EvalReport) -> str:
    text = f"Generator `{report.generator}` · Judge `{report.judge}`"
    if report.smoke_test:
        text = "**Smoke test.** The rerank preset uses token overlap without model weights.\n\n" + text
    if report.judge == "LexicalJudge":
        text += "\n\nFaithfulness and relevance are offline word-overlap estimates."
    return text


def write_report(report: EvalReport, root: Path) -> Path:
    directory = root / report.run_id
    directory.mkdir(parents=True)
    (directory / "report.json").write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    lines = [
        f"# {report.config_name} evaluation", "",
        f"{report.corpus} {report.version} · {report.case_count} questions · K = {report.k}",
        "", _methods(report), "", f"Reranker `{report.reranker}`", "",
        "| Metric | Macro average | Questions scored |", "|---|---:|---:|",
    ]
    for name in METRICS:
        lines.append(_row([
            _title(name, report.k), _value(report.metrics[name]), str(report.metric_counts[name])
        ]))
    lines += [
        "", "A dash means no scored questions. Retrieval and answer rate use answerable "
        "questions. Abstention accuracy uses unanswerable and wrong-version questions.",
        "", "A missed source, invalid citation, incorrect abstention decision or judge score "
        "below 0.5 is recorded as a failure.",
        "", "## Failures", "",
    ]
    failures = [
        _row([case.id, layer, reason])
        for case in report.cases for layer, reason in case.failures.items()
    ]
    if failures:
        lines += ["| Question | Layer | Detail |", "|---|---|---|", *failures]
    else:
        lines.append("No failures recorded.")
    audits = [case for case in report.cases if case.human_audit_score is not None]
    if audits:
        lines += ["", "## Human audit", "", "| ID | Human | Faithfulness | Relevance |",
                  "|---|---:|---:|---:|"]
        for case in audits:
            lines.append(_row([
                case.id, _value(case.human_audit_score), _value(case.metrics["faithfulness"]),
                _value(case.metrics["answer_relevance"]),
            ]))
    (directory / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return directory


def ablation_table(reports: Sequence[EvalReport]) -> str:
    first = reports[0]
    lines = [
        "# Retrieval ablations", "", f"{first.case_count} questions · K = {first.k}",
        "", _methods(first), "",
        _row(["Experiment", "Reranker", *[_title(m, first.k) for m in METRICS]]),
        _row(["---", "---", *(["---:"] * len(METRICS))]),
    ]
    for report in reports:
        if (report.dataset_hash, report.k) != (first.dataset_hash, first.k):
            raise ValueError("Ablations require the same questions and K")
        lines.append(_row([
            f"[{report.config_name}]({report.run_id}/results.md)", report.reranker,
            *[_value(report.metrics[m]) for m in METRICS],
        ]))
    return "\n".join(lines) + "\n"


def has_errors(report: EvalReport) -> bool:
    return any(key.endswith("_error") for row in report.cases for key in row.failures)


def compare(
    before: EvalReport, after: EvalReport, tolerances: dict[str, float]
) -> tuple[str, bool]:
    if (before.dataset_hash, before.k) != (after.dataset_hash, after.k):
        raise ValueError("Reports must use the same dataset and K")
    for name, value in tolerances.items():
        if name not in METRICS or not 0 <= value <= 1:
            raise ValueError(f"Invalid metric or drop tolerance: {name}={value}")
    lines = [
        f"# {before.config_name} → {after.config_name}", "",
        "| Metric | Before | After | Delta | Allowed drop | CI |",
        "|---|---:|---:|---:|---:|---|",
    ]
    failed = has_errors(after)
    for name in METRICS:
        old, new = before.metrics[name], after.metrics[name]
        delta = new - old if old is not None and new is not None else None
        allowed = tolerances.get(name)
        status = "—"
        if allowed is not None and old is not None:
            violation = delta is None or delta < -allowed - 1e-12
            failed |= violation
            status = "FAIL" if violation else "pass"
        lines.append(_row([
            _title(name, before.k), _value(old), _value(new),
            f"{delta:+.4f}" if delta is not None else "—", _value(allowed), status,
        ]))
    previous = {c.id for c in before.cases if c.failures}
    current = {c.id for c in after.cases if c.failures}
    for label, ids in [("Newly regressed", current - previous), ("Newly fixed", previous - current)]:
        lines += ["", f"## {label}", "", ", ".join(f"`{x}`" for x in sorted(ids)) or "None"]
    if has_errors(after):
        lines += ["", "The candidate run has execution errors."]
    return "\n".join(lines) + "\n", failed
