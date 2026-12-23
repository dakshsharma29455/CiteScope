"""Start CiteScope with a saved evaluation and its documentation."""

import argparse
import json
import os
import sys
import threading
import traceback
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

from rag_eval.config import load_config
from rag_eval.eval.cli import PRESETS
from rag_eval.eval.judge import LexicalJudge
from rag_eval.eval.reporting import ablation_table, has_errors, write_report
from rag_eval.eval.runner import evaluate, load_cases, timestamp
from rag_eval.generate import generate_answer
from rag_eval.ingest import default_chunk_key
from rag_eval.llm import ExtractiveClient
from rag_eval.retrieval import Retriever
from rag_eval.retrieval.dense import SentenceTransformerEmbedder


class Workspace:
    def __init__(self, directory: Path):
        self.directory = directory
        self.configs = {
            name: load_config(directory / "configs" / f"{name}.yaml") for name in PRESETS
        }
        self.cases = load_cases(directory / "questions.jsonl")
        self.busy = threading.Lock()
        self.status = ""
        self.reports = []
        for name in PRESETS:
            latest = max(directory.glob(f"*_{name}/report.json"), default=None)
            if latest:
                self.reports.append(self.summary(json.loads(latest.read_bytes())))

    @staticmethod
    def summary(report: dict) -> dict:
        return {
            "preset": report["config_name"],
            "run_id": report["run_id"],
            "metrics": report["metrics"],
            "k": report["k"],
            "failures": [
                {"question": c["question"], "issues": c["failures"]}
                for c in report["cases"] if c["failures"]
            ],
        }

    def state(self) -> dict:
        config = self.configs["hybrid_rerank"]
        return {
            "corpus": config.corpus.name,
            "version": config.corpus.version,
            "questions": len(self.cases),
            "reports": self.reports,
            "status": self.status,
        }

    @lru_cache(maxsize=2)
    def embedder(self, path: str | None) -> SentenceTransformerEmbedder:
        return SentenceTransformerEmbedder(path)

    @lru_cache(maxsize=4)
    def index(self, name: str) -> Retriever:
        config = self.configs[name]
        path = ROOT / "data/processed" / f"{default_chunk_key(config)}.jsonl"
        settings = config.retrieval
        provider = None
        if settings.embedding_provider == "sentence_transformers":
            provider = self.embedder(settings.embedding_model)
        return Retriever.from_jsonl(config, path, embedder=provider)

    def ask(self, data: dict) -> dict:
        name = data.get("preset", "hybrid_rerank")
        query = data.get("question")
        if name not in PRESETS or not isinstance(query, str) or not 1 <= len(query.strip()) <= 1500:
            raise ValueError("Choose a preset and enter a question of up to 1,500 characters.")
        self.status = "Searching the documentation"
        config = self.configs[name]
        hits = self.index(name).retrieve(query.strip(), version=config.corpus.version)
        answer = generate_answer(
            query.strip(), hits, ExtractiveClient(), corpus=config.corpus.name,
            version=config.corpus.version, settings=config.generation,
        )
        return {"answer": answer.model_dump(), "hits": [hit.model_dump() for hit in hits]}

    def run_all(self) -> dict:
        reports = []
        for i, name in enumerate(PRESETS, 1):
            self.status = f"Evaluating {name.replace('_', ' ')} ({i} of {len(PRESETS)})"
            report = evaluate(
                self.cases, self.index(name), ExtractiveClient(), LexicalJudge(), config_name=name
            )
            write_report(report, self.directory)
            if has_errors(report):
                raise RuntimeError(f"Evaluation errors in {report.run_id}/report.json")
            reports.append(report)
        output = self.directory / f"{timestamp()}_ablations.md"
        output.write_text(ablation_table(reports), encoding="utf-8")
        self.reports = [self.summary(r.model_dump()) for r in reports]
        return {"file": output.name}


class LocalServer(ThreadingHTTPServer):
    def __init__(self, workspace: Workspace, port: int):
        self.workspace = workspace
        super().__init__(("127.0.0.1", port), Handler)


class Handler(BaseHTTPRequestHandler):
    server: LocalServer

    def respond(self, data: dict | bytes, status: int = 200) -> None:
        html = isinstance(data, bytes)
        body = data if html else json.dumps(data, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", ("text/html" if html else "application/json") + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'none'; script-src 'unsafe-inline'; "
                         "style-src 'unsafe-inline'; connect-src 'self'; img-src data:; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(body)

    def local_request(self) -> bool:
        port = self.server.server_port
        host = self.headers.get("Host")
        origin = self.headers.get("Origin")
        return host in (f"localhost:{port}", f"127.0.0.1:{port}") and (
            not origin or origin == f"http://{host}"
        )

    def do_GET(self) -> None:
        if not self.local_request():
            return self.respond({"error": "Local requests only."}, 403)
        path = urlsplit(self.path).path
        if path == "/":
            return self.respond(Path(__file__).with_name("localhost.html").read_bytes())
        if path == "/api/state":
            return self.respond(self.server.workspace.state())
        self.respond({"error": "Unknown path."}, 404)

    def do_POST(self) -> None:
        if not self.local_request() or self.headers.get_content_type() != "application/json":
            return self.respond({"error": "Use local JSON requests."}, 403)
        if self.path not in ("/api/ask", "/api/evaluate"):
            return self.respond({"error": "Unknown path."}, 404)
        app = self.server.workspace
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 16384:
                return self.respond({"error": "Invalid request length."}, 400)
            data = json.loads(self.rfile.read(length))
            if not isinstance(data, dict):
                raise ValueError("Expected a JSON object.")
            if not app.busy.acquire(blocking=False):
                return self.respond({"error": "A local run is in progress. Try again shortly."}, 409)
            try:
                result = app.ask(data) if self.path == "/api/ask" else app.run_all()
            finally:
                app.status = ""
                app.busy.release()
        except ValueError as exc:
            return self.respond({"error": str(exc)}, 400)
        except Exception as exc:
            traceback.print_exc()
            return self.respond({"error": str(exc)}, 500)
        self.respond(result)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--run-dir", type=Path, help="Saved run with configs/ and questions.jsonl")
    args = parser.parse_args()
    os.chdir(ROOT)
    directory = args.run_dir
    if not directory:
        directory = max(
            (p.parent for p in Path("evals/runs").glob("*/questions.jsonl")
             if (p.parent / "configs").is_dir()), default=None,
        )
    if not directory:
        parser.error("No saved dataset found. Supply --run-dir.")
    with LocalServer(Workspace(directory), args.port) as server:
        print(f"CiteScope is serving {directory} at http://localhost:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
