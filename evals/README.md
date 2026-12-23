# Evaluating a documentation snapshot with CiteScope

Run these commands from the repository root. The eight questions in
`golden_qa.jsonl` target the short, locally authored examples in
`evals/fixtures/fastapi/`. They exercise the pipeline and do not measure
performance on the full FastAPI documentation.

## Offline smoke test

```sh
uv run python evals/run_eval.py --config config/configs/hybrid.yaml --smoke
uv run python scripts/run_ablations.py --smoke
```

The smoke test ingests the examples in a temporary directory. It uses a token
overlap scorer for the reranking step. Each report identifies the scorer used.
The four-preset command writes a linked `*_ablations.md` table in `evals/runs/`.

## Evaluate your own snapshot

```sh
uv run python evals/run_eval.py --config config/configs/hybrid.yaml --dataset evals/my_qa.jsonl --k 5
uv run --extra models python scripts/run_ablations.py --dataset evals/my_qa.jsonl --input data/raw/fastapi/0.115.0
```

Without `--input`, the runner looks for the processed chunk file matching each
preset and ingests the configured raw snapshot if that file is absent.
Use `--input` to rebuild from the same local files for every experiment.
A single run also accepts `--chunks path/to/file.jsonl`. For the real reranker,
set `retrieval.reranker_model` in `hybrid_rerank.yaml` to a local cross-encoder
directory. No model weights are downloaded by the evaluator.

Use one JSON object per line, with a unique string ID. For example,

```json
{"id":"query","question":"How do I validate query parameters?","version":"0.115.0","expected_doc_urls":["parameters.md#query-parameters"],"is_unanswerable":false,"notes":"Check section matching.","human_audit_score":0.8}
```

A nonempty `expected_chunk_ids` array takes precedence over URLs. For a fair
comparison between chunking strategies, prefer URLs or section targets such as
`guide.md#tutorial/path-parameters`. A section includes its descendants.
For an unavailable answer, set `is_unanswerable` to true and use an empty URL
array. A different version from the configured snapshot also requires abstention.

## Generation and judging

The default generator extracts a passage. The default lexical judge measures
answer word coverage by quotes and question word coverage by the answer.
These are offline proxies. Use `--judge none` to omit both scores.

To use an OpenAI-compatible server running locally, specify the generator
and judge separately. Replace the model IDs with ones served by your endpoint.

```sh
uv run python evals/run_eval.py --config config/configs/hybrid.yaml --provider local --model answer-model --judge local --judge-model judge-model --judge-base-url http://127.0.0.1:8000/v1
```

Both providers also support `openai` and `gemini`, using `OPENAI_API_KEY` and
`GEMINI_API_KEY` respectively. Selecting a hosted provider sends the question
and selected evidence to that service. The judge also receives the answer.
Human audit scores and expected sources stay out of both prompts.

## Reading a run

Each UTC timestamped run contains `report.json` with the configuration, dataset
fingerprint, retrieved hits, prompt order, answers, scores and failure reasons.
`results.md` shows means, sample counts, failures and optional human ratings.
All scores range from 0 to 1. A missing score is excluded from the mean.

| Metric | Per-question calculation |
| --- | --- |
| Recall@K | Fraction of distinct expected targets retrieved |
| Hit rate@K | 1 if any target was retrieved |
| MRR@K | Reciprocal rank of the first match, or 0 for a miss |
| Context precision | Matching chunks divided by returned chunks up to K, or 0 for an empty list |
| Citation validity rate | Fraction of distinct markers with matching inline references, source metadata and exact quotes. Rejected citation drafts score 0 |
| Faithfulness | Judge assessment of support for claims by their evidence |
| Answer relevance | Judge assessment of how directly the answer addresses the question |
| Abstention accuracy | Fraction of unanswerable and wrong-version cases that were refused |
| Answer rate | Fraction of answerable cases receiving an answer |

Retrieval averages use answerable questions. Generation judges score issued
answers. Review answer rate alongside conditional judge scores. A missing
target, incorrect refusal decision, failed citation check, execution error or
judge score below 0.5 marks a case as failed. The optional `human_audit_score`
uses the same 0–1 scale and appears alongside both judge scores for calibration.

## Comparing runs in CI

```sh
uv run python evals/compare.py reference/report.json candidate/report.json --max-drop 0.02 --threshold recall_at_k=0.01 --threshold abstention_accuracy=0
```

The comparison requires the same questions, reference labels and K. Deltas
are candidate minus reference. A newly regressed ID passed previously and now
fails. A newly fixed ID made the reverse transition. Without thresholds,
metric deltas are informational. `--threshold` can be repeated and overrides
`--max-drop` for individual metrics. A drop greater than its tolerance, a
missing previously scored metric with a tolerance, or a candidate execution
error exits with status 1. Invalid arguments or incompatible reports exit
with status 2.
