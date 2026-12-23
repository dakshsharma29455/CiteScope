import json
import logging
from pathlib import Path

import pytest
from pydantic import ValidationError

from rag_eval.config import FixedChunks, SectionChunks, load_config
from rag_eval.ingest import IngestSummary, ingest
from rag_eval.schemas import Chunk

PRESETS = Path(__file__).resolve().parents[1] / "config" / "configs"
CODE = """```python
# Not a heading
if a | b:
    print("hello")
```"""
TABLE = """| Name | Value |
| :--- | ---: |
| x | 1 |
| y | 2 |"""


def read_chunks(summary: IngestSummary) -> list[Chunk]:
    lines = summary.output_path.read_text(encoding="utf-8").splitlines()
    chunks = [Chunk.model_validate_json(line) for line in lines]
    assert len(chunks) == summary.chunk_count
    estimates = [json.loads(line)["token_estimate"] for line in lines]
    assert estimates == [chunk.token_estimate for chunk in chunks]
    assert summary.avg_tokens == pytest.approx(sum(estimates) / len(chunks))
    return chunks


@pytest.mark.parametrize("mode", ["fixed", "structure"])
@pytest.mark.parametrize("limit", [8, 36])
def test_atomic_blocks(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, mode: str, limit: int
) -> None:
    source = tmp_path / "sample.md"
    source.write_text(
        "# Tutorial\n\n" + "before " * 30 + f"\n\n{CODE}\n\n{TABLE}\n\n" + "after " * 42,
        encoding="utf-8",
    )
    config = load_config(PRESETS / "baseline.yaml")
    config.chunking = (
        FixedChunks(strategy="fixed", max_tokens=limit, overlap_tokens=5)
        if mode == "fixed"
        else SectionChunks(strategy="structure", max_tokens=limit)
    )
    with caplog.at_level(logging.WARNING, logger="rag_eval.ingest"):
        summary = ingest(config, input_path=source, output_dir=tmp_path)
    chunks = read_chunks(summary)
    assert summary.tables_preserved == summary.code_blocks_preserved == 1
    assert all(c.heading_path == ["Tutorial"] for c in chunks)
    for atom in (CODE, TABLE):
        assert sum(c.content.count(atom) for c in chunks) == 1
    assert sum(c.content.count("```") for c in chunks) == 2
    assert sum(c.content.count("| x | 1 |") for c in chunks) == 1
    oversized = [c.content for c in chunks if c.token_estimate > limit]
    if limit == 8:
        assert oversized == [CODE, TABLE]
        assert "oversized code" in caplog.text
        assert "oversized table" in caplog.text
    else:
        assert oversized == []
        assert not caplog.records


def test_fixed_overlap(tmp_path: Path) -> None:
    source = tmp_path / "numbers.md"
    source.write_text("one two three four five six seven eight nine", encoding="utf-8")
    config = load_config(PRESETS / "baseline.yaml")
    config.chunking = FixedChunks(strategy="fixed", max_tokens=5, overlap_tokens=2)
    chunks = read_chunks(ingest(config, input_path=source, output_dir=tmp_path))
    assert [c.content for c in chunks] == [
        "one two three four five",
        "four five six seven eight",
        "seven eight nine",
    ]
    with pytest.raises(ValidationError, match="overlap_tokens"):
        FixedChunks(strategy="fixed", max_tokens=5, overlap_tokens=5)


def test_nested_fences_and_pipe_tables(tmp_path: Path) -> None:
    source = tmp_path / "nested.md"
    code = "> ````md\n> ```py\n> print(42)\n> ```\n> ````"
    table = "Field | Type\n--- | ---\nname | str"
    source.write_text(f"{code}\n\n{table}\n\nEnd", encoding="utf-8")
    config = load_config(PRESETS / "structure.yaml")
    config.chunking = SectionChunks(strategy="structure", max_tokens=4)
    summary = ingest(config, input_path=source, output_dir=tmp_path)
    assert [c.content for c in read_chunks(summary)] == [code, table, "End"]


def test_section_paths_and_repeatable_ids(tmp_path: Path) -> None:
    config = load_config(PRESETS / "structure.yaml")
    documents = {
        "z.md": (
            "# Tutorial\n## Path Parameters\n### Validation\nCheck the ID."
            "\n## Query\nMore.\n## Query\nMore."
        ),
        "nested/a.markdown": "---\ndoc_url: https://example.org/guide\n---\n# Guide\nCafé",
    }
    outputs = []
    for directory, names in [("first", documents), ("second", reversed(documents))]:
        root = tmp_path / directory
        for name in names:
            file = root / name
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text(documents[name], encoding="utf-8")
        result = ingest(
            config, input_path=root, output_dir=tmp_path, run_chunk_key=directory
        )
        outputs.append(result.output_path.read_bytes())
    assert outputs[0] == outputs[1]
    chunks = read_chunks(result)
    assert [c.doc_url for c in chunks] == ["https://example.org/guide"] + ["z.md"] * 3
    assert chunks[1].heading_path == ["Tutorial", "Path Parameters", "Validation"]
    assert chunks[1].content == "Check the ID."
    assert chunks[2].heading_path == chunks[3].heading_path == ["Tutorial", "Query"]
    ids = {c.chunk_id for c in chunks}
    assert len(ids) == len(chunks)
    config.corpus.version = "0.116.0"
    other = read_chunks(ingest(config, input_path=root, output_dir=tmp_path))
    assert ids.isdisjoint(c.chunk_id for c in other)


def test_invalid_snapshot_keeps_previous_run(tmp_path: Path) -> None:
    config = load_config(PRESETS / "baseline.yaml")
    source = tmp_path / "guide.md"
    source.write_text("Valid document", encoding="utf-8")
    summary = ingest(config, input_path=tmp_path, output_dir=tmp_path)
    previous = summary.output_path.read_bytes()
    (tmp_path / "invalid.md").write_bytes(b"\xff")
    with pytest.raises(UnicodeDecodeError):
        ingest(config, input_path=tmp_path, output_dir=tmp_path)
    assert summary.output_path.read_bytes() == previous


def test_local_html_snapshot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    config = load_config(PRESETS / "hybrid.yaml")
    folder = Path("data/raw") / config.corpus.name / config.corpus.version
    folder.mkdir(parents=True)
    (folder / "guide.html").write_text(
        """<head><link rel="canonical" href="https://example.org/html"></head>
        <main><nav>Ignore this</nav><h1>Guide</h1><h2>Inputs</h2>
        <p>Use <code>x</code>.</p><pre><code>if x &lt; 1:
    return x</code></pre>
        <table><tr><th>ID</th><th>Type</th></tr>
        <tr><td>1</td><td>int</td></tr></table></main>""",
        encoding="utf-8",
    )
    summary = ingest(config, run_chunk_key="example")
    assert summary.output_path == Path("data/processed/example.jsonl")
    assert summary.code_blocks_preserved == summary.tables_preserved == 1
    [chunk] = read_chunks(summary)
    assert chunk.doc_url == "https://example.org/html"
    assert chunk.version == config.corpus.version
    assert chunk.heading_path == ["Guide", "Inputs"]
    assert "Ignore this" not in chunk.content
    assert "Use x." in chunk.content
    assert "```\nif x < 1:\n    return x\n```" in chunk.content
    assert "| ID | Type |\n| --- | --- |\n| 1 | int |" in chunk.content
