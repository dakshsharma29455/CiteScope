"""Evaluate each question against the configured corpus snapshot."""

import hashlib
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path

import httpx

from ..generate import GenerationTrace, generate_answer, validate_citations
from ..llm import LLMClient
from ..retrieval import Retriever
from ..schemas import CaseResult, EvalCase, EvalReport, Metrics
from .judge import Judge
from .metrics import METRICS, citation_validity_rate, macro_average, retrieval_metrics


def load_cases(path: Path) -> list[EvalCase]:
    cases: dict[str, EvalCase] = {}
    with path.open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                case = EvalCase.model_validate_json(line)
            except ValueError as exc:
                raise ValueError(f"{path}, line {number}: {exc}") from exc
            if case.id in cases:
                raise ValueError(f"{path}, line {number}: duplicate id {case.id!r}")
            cases[case.id] = case
    if not cases:
        raise ValueError(f"No cases in {path}")
    return list(cases.values())


def evaluate_case(
    case: EvalCase, retriever: Retriever, client: LLMClient, judge: Judge | None, k: int
) -> CaseResult:
    config = retriever.config
    should_abstain = case.is_unanswerable or case.version != config.corpus.version
    if not should_abstain and not (case.expected_chunk_ids or case.expected_doc_urls):
        raise ValueError(f"{case.id} needs expected URLs or chunk IDs")
    metrics: Metrics = dict.fromkeys(METRICS)
    failures: dict[str, str] = {}
    hits = []
    answer = None
    reason = None
    trace = GenerationTrace()
    stage = "retrieval"
    try:
        # Use the experiment's filters. Never give the retriever the gold labels.
        hits = retriever.retrieve(case.question, top_k=k)
        if not should_abstain:
            metrics.update(retrieval_metrics(case, hits, k))
            if metrics["recall_at_k"] != 1:
                failures["retrieval"] = "Missing one or more expected sources."

        stage = "generation"
        answer = generate_answer(
            case.question, hits, client, corpus=config.corpus.name,
            version=case.version, settings=config.generation, trace=trace,
        )
        if should_abstain:
            metrics["abstention_accuracy"] = float(answer.abstained)
        else:
            metrics["answer_rate"] = float(not answer.abstained)
        if should_abstain != answer.abstained:
            failures["generation"] = answer.refusal_reason or "Answered despite missing evidence."

        errors = trace.citation_errors + validate_citations(answer, trace.context)
        if errors:
            failures["citations"] = " ".join(errors)
        metrics["citation_validity_rate"] = (
            0.0 if trace.citation_errors else citation_validity_rate(answer, trace.context)
        )
        if judge is not None and not answer.abstained:
            stage = "judge"
            scores = judge.score(case.question, answer, trace.context)
            reason = scores.reason
            for name in ("faithfulness", "answer_relevance"):
                value = getattr(scores, name)
                metrics[name] = value
                if value < 0.5:
                    failures[name] = f"Score {value:.3f} below 0.5."
    except (httpx.HTTPError, OSError, ValueError, RuntimeError) as exc:
        # An unavailable service is an execution error, never a correct abstention.
        failures[f"{stage}_error"] = f"{type(exc).__name__}: {exc}"
    return CaseResult(
        **case.model_dump(), should_abstain=should_abstain, metrics=metrics,
        hits=hits, context_chunk_ids=[c.chunk_id for c in trace.context],
        answer=answer, judge_reason=reason, failures=failures,
    )


def timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def evaluate(
    cases: Sequence[EvalCase],
    retriever: Retriever,
    client: LLMClient,
    judge: Judge | None,
    *,
    config_name: str,
    k: int | None = None,
) -> EvalReport:
    config = retriever.config
    cutoff = config.retrieval.top_k if k is None else k
    if cutoff < 1 or not cases:
        raise ValueError("Evaluation requires a positive k and at least one case")
    rows = [evaluate_case(case, retriever, client, judge, cutoff) for case in cases]
    metrics, counts = macro_average([row.metrics for row in rows])
    dataset = "\n".join(
        c.model_dump_json(exclude={"human_audit_score", "notes"})
        for c in sorted(cases, key=lambda c: c.id)
    )
    return EvalReport(
        run_id=f"{timestamp()}_{config_name}", config_name=config_name,
        corpus=config.corpus.name, version=config.corpus.version, k=cutoff,
        dataset_hash=hashlib.sha256(dataset.encode()).hexdigest(),
        generator=_label(client), judge=_label(judge), reranker=_label(retriever.reranker),
        config=config.model_dump(mode="json"), case_count=len(rows),
        metrics=metrics, metric_counts=counts, cases=rows,
    )


def _label(component: object | None) -> str:
    if component is None:
        return "disabled"
    client = getattr(component, "client", component)
    model = getattr(client, "model", None)
    suffix = f" ({model})" if isinstance(model, str) else ""
    provider = f"/{type(client).__name__}" if client is not component else ""
    return type(component).__name__ + provider + suffix
