# CiteScope

CiteScope answers questions about versioned documentation, checks citations
against retrieved passages, and compares retrieval strategies on a shared set
of questions.

## Quick start

Use Python 3.11 or newer. Run these commands from the repository root in a
virtual environment.

```sh
python -m pip install -e ".[dev]"
python -m pytest -q
python scripts/run_ablations.py --smoke
```

The smoke test runs four presets on eight sample questions. It uses hash
embeddings, a token-overlap reranker, extractive answers and a lexical judge.
After installation it works offline without API keys. Open the newest
`evals/runs/*_ablations.md` to compare results and inspect individual failures.

To try a question with the bundled examples, run

```sh
python scripts/ingest.py --config config/configs/hybrid.yaml --input evals/fixtures/fastapi
python scripts/ask.py --config config/configs/hybrid.yaml --query "How do I use Depends()?"
```

## Browser and local models

The [FastAPI 0.115.0 benchmark](evals/benchmarks/fastapi-0.115.0) includes
20 questions and four configurations for local Sentence Transformers models.
The model weights, documentation snapshots and generated reports stay local.

1. Install the model dependencies with `python -m pip install -e ".[models]"`.
2. Save [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
   in `models/all-MiniLM-L6-v2/` and [ms-marco-MiniLM-L6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2)
   in `models/cross-encoder/`.
3. Place the [FastAPI tutorial snapshot](https://github.com/fastapi/fastapi/tree/0.115.0/docs/en/docs/tutorial)
   in `data/raw/fastapi/0.115.0/`. Preserve relative paths such as
   `dependencies/index.md`. For code examples, expand the Markdown includes
   from the matching release's `docs_src/` directory before ingestion.
4. From PowerShell, prepare a workspace and start the browser interface.

```powershell
$run = "evals/runs/fastapi-0.115.0"
Copy-Item -Recurse evals/benchmarks/fastapi-0.115.0 $run
python scripts/ingest.py --config "$run/configs/baseline.yaml"
python scripts/ingest.py --config "$run/configs/structure.yaml"
python scripts/serve.py --run-dir $run
```

Open [localhost:8000](http://localhost:8000) to ask questions, inspect
citations, or run all four presets. The hybrid presets reuse the structure
index. On later starts, only the server command is needed.

See the [evaluation guide](evals/README.md) for dataset fields, LLM providers,
metric definitions and regression thresholds for CI.
