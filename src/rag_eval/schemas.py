"""Data exchanged by the retrieval and evaluation stages."""

import re
from typing import Annotated, Literal

from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    NonNegativeInt,
    PositiveInt,
    computed_field,
)

# One token per word or punctuation mark, independent of any model or download.
TOKEN_RE = re.compile(r"\w+|[^\w\s]")


class Chunk(BaseModel):
    chunk_id: str
    corpus: str
    version: str
    doc_url: str = Field(validation_alias=AliasChoices("doc_url", "source"))
    content: str = Field(validation_alias=AliasChoices("content", "text"))
    heading_path: list[str] = Field(default_factory=list)
    metadata: dict[str, str] = Field(default_factory=dict)

    @computed_field
    @property
    def token_estimate(self) -> int:
        return len(TOKEN_RE.findall(self.content))

    @property
    def source(self) -> str:
        return self.doc_url

    @property
    def text(self) -> str:
        return self.content


RetrievalSource = Literal["bm25", "dense", "rrf", "rerank"]


class RetrievalHit(BaseModel):
    chunk: Chunk
    score: FiniteFloat
    rank: PositiveInt
    source: RetrievalSource
    source_scores: dict[RetrievalSource, FiniteFloat] = Field(default_factory=dict)


class Citation(BaseModel):
    marker: str = Field(pattern=r"^\[C[1-9][0-9]*\]$")
    chunk_id: str
    doc_url: str
    heading_path: list[str]
    quote: str = Field(min_length=1)


class AnswerWithCitations(BaseModel):
    abstained: bool
    refusal_reason: str | None = None
    answer: str
    citations: list[Citation] = Field(default_factory=list)


UnitScore = Annotated[FiniteFloat, Field(ge=0, le=1)]
Metrics = dict[str, UnitScore | None]


class EvalCase(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)

    id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    version: str = Field(min_length=1)
    expected_doc_urls: list[str]
    expected_chunk_ids: list[str] | None = None
    is_unanswerable: bool
    notes: str = ""
    human_audit_score: UnitScore | None = None


class CaseResult(EvalCase):
    should_abstain: bool
    metrics: Metrics
    hits: list[RetrievalHit]
    context_chunk_ids: list[str]
    answer: AnswerWithCitations | None
    judge_reason: str | None = None
    failures: dict[str, str]


class EvalReport(BaseModel):
    run_id: str
    smoke_test: bool = False
    config_name: str
    corpus: str
    version: str
    case_count: NonNegativeInt
    k: PositiveInt
    dataset_hash: str
    generator: str
    judge: str
    reranker: str
    config: dict[str, object]
    metrics: Metrics
    metric_counts: dict[str, NonNegativeInt]
    cases: list[CaseResult]
