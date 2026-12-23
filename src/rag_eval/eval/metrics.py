"""Per-query metrics on a 0–1 scale. None means the metric is inapplicable."""

import re
from collections.abc import Sequence
from statistics import fmean
from urllib.parse import unquote, urldefrag

from ..schemas import AnswerWithCitations, Chunk, EvalCase, Metrics, RetrievalHit

RETRIEVAL = ("recall_at_k", "hit_rate_at_k", "mrr_at_k", "context_precision")
METRICS = (*RETRIEVAL, "citation_validity_rate", "faithfulness", "answer_relevance",
           "abstention_accuracy", "answer_rate")


def _slug(value: str) -> str:
    return re.sub(r"[\W_]+", "-", unquote(value).casefold()).strip("-")


def _matches_url(target: str, chunk: Chunk) -> bool:
    url, section = urldefrag(target)
    actual_url, anchor = urldefrag(chunk.doc_url)
    if url.rstrip("/") != actual_url.rstrip("/"):
        return False
    if not section:
        return True
    # A section includes all subsections. Accept a slug or a complete heading path.
    headings = chunk.heading_path
    anchors = [anchor, *headings, *("/".join(headings[:i]) for i in range(1, len(headings) + 1))]
    return any(_slug(section) == _slug(name) for name in anchors if name)


def retrieval_metrics(case: EvalCase, hits: Sequence[RetrievalHit], k: int) -> Metrics:
    if k < 1:
        raise ValueError("k must be positive")
    targets = set(case.expected_chunk_ids or case.expected_doc_urls)
    if not targets or case.is_unanswerable:
        return dict.fromkeys(RETRIEVAL)
    found: set[str] = set()
    relevant = 0
    first = 0
    top = sorted(hits, key=lambda hit: hit.rank)[:k]
    for rank, hit in enumerate(top, start=1):
        chunk = hit.chunk
        if chunk.version != case.version:
            continue
        if case.expected_chunk_ids:
            matches = targets.intersection([chunk.chunk_id])
        else:
            matches = {url for url in targets if _matches_url(url, chunk)}
        if matches:
            found.update(matches)
            relevant += 1
            first = first or rank
    return {
        "recall_at_k": len(found) / len(targets),
        "hit_rate_at_k": float(bool(found)),
        "mrr_at_k": 1 / first if first else 0.0,
        "context_precision": relevant / len(top) if top else 0.0,
    }


def citation_validity_rate(
    answer: AnswerWithCitations, context: Sequence[Chunk]
) -> float | None:
    """Fraction of distinct markers with exact source, metadata and quote matches."""
    inline = set(re.findall(r"\[C[0-9]+\]", answer.answer))
    markers = inline | {c.marker for c in answer.citations}
    if not markers:
        return None if answer.abstained else 0.0
    sources = {f"[C{i}]": chunk for i, chunk in enumerate(context, 1)}
    valid = 0
    for marker in inline:
        chunk = sources.get(marker)
        refs = [c for c in answer.citations if c.marker == marker]
        if chunk and refs and all(
            c.chunk_id == chunk.chunk_id and c.doc_url == chunk.doc_url
            and c.heading_path == chunk.heading_path
            and c.quote.strip() and c.quote in chunk.content
            for c in refs
        ):
            valid += 1
    return valid / len(markers)


def macro_average(rows: Sequence[Metrics]) -> tuple[Metrics, dict[str, int]]:
    means: Metrics = {}
    counts: dict[str, int] = {}
    for name in METRICS:
        values = [value for row in rows if (value := row.get(name)) is not None]
        means[name] = fmean(values) if values else None
        counts[name] = len(values)
    return means, counts
