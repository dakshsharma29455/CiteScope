"""Load and inspect a local YAML preset."""

import argparse
from pathlib import Path
from typing import Literal, Self

import yaml
from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    NonNegativeInt,
    PositiveInt,
    model_validator,
)


class _Settings(BaseModel):
    model_config = ConfigDict(
        extra="forbid", strict=True, str_strip_whitespace=True, str_min_length=1
    )


class Corpus(_Settings):
    name: str
    version: str


class _Chunking(_Settings):
    max_tokens: PositiveInt = Field(
        default=512, validation_alias=AliasChoices("max_tokens", "size_tokens")
    )


class FixedChunks(_Chunking):
    strategy: Literal["fixed"]
    overlap_tokens: NonNegativeInt | None = None

    @property
    def size_tokens(self) -> int:
        return self.max_tokens

    @model_validator(mode="after")
    def check_overlap(self) -> Self:
        if self.overlap_tokens is None:
            self.overlap_tokens = self.max_tokens // 8
        if self.overlap_tokens >= self.max_tokens:
            raise ValueError("overlap_tokens must be smaller than max_tokens")
        return self


class SectionChunks(_Chunking):
    """Split documents at section headings."""

    strategy: Literal["structure", "section"]


class Retrieval(_Settings):
    methods: list[Literal["dense", "bm25"]] = Field(min_length=1)
    filter_by: list[Literal["corpus", "version"]] = Field(default_factory=list)
    heading_prefix: list[str] = Field(default_factory=list)
    top_k: PositiveInt = 5
    candidate_k: PositiveInt = 50
    embedding_provider: Literal["hash", "sentence_transformers"] = "hash"
    embedding_model: str | None = None
    fusion: Literal["rrf"] | None = None
    rrf_k: NonNegativeInt = 60
    reranker: Literal["cross_encoder"] | None = None
    reranker_model: str | None = None

    @model_validator(mode="after")
    def check_fusion(self) -> Self:
        if len(set(self.methods)) != len(self.methods):
            raise ValueError("Retrieval methods must be unique")
        if (len(self.methods) > 1) != (self.fusion is not None):
            raise ValueError("Use RRF exactly when combining BM25 and dense retrieval")
        if self.top_k > self.candidate_k:
            raise ValueError("top_k cannot exceed candidate_k")
        return self


class Generation(_Settings):
    min_similarity: FiniteFloat = Field(default=0.2, ge=-1, le=1)
    min_rerank: FiniteFloat = 0.5


class Config(_Settings):
    corpus: Corpus
    chunking: FixedChunks | SectionChunks = Field(discriminator="strategy")
    retrieval: Retrieval
    generation: Generation = Field(default_factory=Generation)


def load_config(path: str | Path) -> Config:
    return Config.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Validate and print a CiteScope evaluation preset."
    )
    parser.add_argument("config", type=Path, help="Path to a YAML preset")
    parser.add_argument(
        "--corpus", nargs=2, metavar=("NAME", "VERSION"),
        help="Override the corpus and version",
    )
    args = parser.parse_args(argv)

    try:
        config = load_config(args.config)
        if args.corpus:
            config.corpus = Corpus(name=args.corpus[0], version=args.corpus[1])
    except (OSError, ValueError, yaml.YAMLError) as exc:
        parser.error(str(exc))
    print(config.model_dump_json(indent=2, exclude_none=True))


if __name__ == "__main__":
    main()
