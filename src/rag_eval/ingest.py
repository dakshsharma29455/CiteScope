"""Deterministic ingestion of local, versioned HTML and Markdown snapshots."""

import hashlib
import json
import logging
import re
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal
from urllib.parse import quote

import yaml
from bs4 import BeautifulSoup, Comment, NavigableString, Tag

from .config import Config, FixedChunks, SectionChunks
from .schemas import TOKEN_RE, Chunk

logger = logging.getLogger(__name__)
_EXTENSIONS = {".md", ".markdown", ".htm", ".html"}
_HEADING = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.+)$")
_QUOTE = re.compile(r"^(?:[ \t]*>[ \t]?)+")
_FENCE = re.compile(r"^\s*(?:(?:[-*+]|\d+[.)])\s+)?(`{3,}|~{3,})")


@dataclass(frozen=True)
class _Block:
    kind: Literal["heading", "text", "code", "table"]
    text: str
    level: int = 0


def _table_separator(line: str) -> bool:
    cells = _QUOTE.sub("", line).strip().strip("|").split("|")
    return "|" in line and all(re.fullmatch(r":?-+:?", c.strip()) for c in cells)


def _markdown_blocks(text: str) -> Iterator[_Block]:
    lines = text.splitlines()
    paragraph: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        following = lines[i + 1] if i + 1 < len(lines) else ""
        fence = _FENCE.match(_QUOTE.sub("", line))
        heading = _HEADING.match(line)
        table = "|" in line and _table_separator(following)
        underline = line.strip() and re.fullmatch(r" {0,3}(=+|-+)\s*", following)
        if line.strip() and not (fence or heading or table or underline):
            paragraph.append(line)
            i += 1
            continue
        if paragraph:
            yield _Block("text", "\n".join(paragraph))
            paragraph.clear()
        start = i
        i += 1
        if fence:
            marker = fence.group(1)
            closer = re.compile(rf"\s*{marker[0]}{{{len(marker)},}}\s*")
            quoted = _QUOTE.match(line)
            while i < len(lines):
                candidate = _QUOTE.sub("", lines[i]) if quoted else lines[i]
                i += 1
                if closer.fullmatch(candidate):
                    break
            yield _Block("code", "\n".join(lines[start:i]))
        elif heading:
            title = re.sub(r"[ \t]+#+\s*$", "", heading[2]).strip()
            yield _Block("heading", title, len(heading[1]))
        elif table:
            i += 1
            while i < len(lines) and "|" in lines[i]:
                if _HEADING.match(lines[i]) or _FENCE.match(_QUOTE.sub("", lines[i])):
                    break
                i += 1
            yield _Block("table", "\n".join(lines[start:i]))
        elif underline:
            yield _Block("heading", line.strip(), 1 if "=" in following else 2)
            i += 1
    if paragraph:
        yield _Block("text", "\n".join(paragraph))


def _html_table(table: Tag) -> str:
    rows = []
    for tr in table.find_all("tr"):
        cells = [
            c.get_text(" ", strip=True).replace("|", r"\|")
            for c in tr.find_all(["td", "th"])
        ]
        if cells:
            rows.append("| " + " | ".join(cells) + " |")
            if len(rows) == 1:
                rows.append("|" + " --- |" * len(cells))
    return "\n".join(rows)


def _html_blocks(root: Tag) -> Iterator[_Block]:
    """Visit block containers once, keeping inline text and nested code together."""
    inline: list[str] = []
    for node in root.children:
        if isinstance(node, Comment):
            continue
        if isinstance(node, NavigableString):
            inline.append(str(node))
            continue
        if not isinstance(node, Tag):
            continue
        if node.name in {"a", "b", "em", "i", "strong", "span", "code", "small"}:
            inline.append(node.get_text())
            continue
        if text := " ".join("".join(inline).split()):
            yield _Block("text", text)
        inline.clear()
        if re.fullmatch(r"h[1-6]", node.name):
            yield _Block("heading", node.get_text(" ", strip=True), int(node.name[1]))
        elif node.name == "pre":
            code = node.get_text()
            longest = max((len(s) for s in re.findall(r"`+", code)), default=0)
            fence = "`" * max(3, longest + 1)
            yield _Block("code", fence + "\n" + code.removesuffix("\n") + "\n" + fence)
        elif node.name == "table":
            if table := _html_table(node):
                yield _Block("table", table)
        else:
            yield from _html_blocks(node)
    if text := " ".join("".join(inline).split()):
        yield _Block("text", text)


def _read_document(path: Path, fallback_url: str) -> tuple[str, Iterator[_Block]]:
    text = path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() in {".html", ".htm"}:
        soup = BeautifulSoup(text, "html.parser")
        canonical = soup.select_one('link[rel~="canonical"][href]')
        url = str(canonical["href"]).strip() if canonical else ""
        for tag in soup.select("head, script, style, nav, footer, .headerlink"):
            tag.decompose()
        return url or fallback_url, _html_blocks(soup.main or soup.article or soup)

    url = ""
    front = re.match(r"\A---[ \t]*\n(.*?)^---[ \t]*(?:\n|$)", text, re.M | re.S)
    if front:
        meta = yaml.safe_load(front[1])
        if isinstance(meta, dict):
            candidate = meta.get("doc_url") or meta.get("url")
            if isinstance(candidate, str):
                url = candidate.strip()
            text = text[front.end():]
    return url or fallback_url, _markdown_blocks(text)


def _windows(
    blocks: Iterable[_Block], settings: FixedChunks | SectionChunks, url: str
) -> Iterator[tuple[tuple[str, ...], str]]:
    """Pack whole atoms and prose tokens. A window cites its first token's path."""
    limit = settings.max_tokens
    fixed = isinstance(settings, FixedChunks)
    overlap = (settings.overlap_tokens or 0) if fixed else 0
    headings: dict[int, str] = {}
    parts: list[tuple[tuple[str, ...], str]] = []
    size = trailing_prose = 0

    def flush(keep: int = 0) -> Iterator[tuple[tuple[str, ...], str]]:
        nonlocal parts, size, trailing_prose
        if parts:
            content = "".join(text for _, text in parts)
            # Remove our paragraph separator without stripping indented fences.
            if content.startswith("\n\n"):
                content = content[2:]
            else:
                content = content.lstrip()
            yield parts[0][0], content
        # Only carry prose. A code block or table must occur exactly once.
        keep = min(keep, trailing_prose)
        parts = parts[-keep:] if keep else []
        size = trailing_prose = keep

    for block in blocks:
        if block.kind == "heading":
            headings = {k: v for k, v in headings.items() if k < block.level}
            headings[block.level] = block.text
            if not fixed:
                yield from flush()
                continue
        path = tuple(headings.values())
        if block.kind in {"code", "table"}:
            count = len(TOKEN_RE.findall(block.text))
            if count > limit:
                yield from flush()
                logger.warning(
                    "%s: preserving oversized %s block (%d tokens, max_tokens=%d)",
                    url, block.kind, count, limit,
                )
                yield path, block.text
                continue
            if size + count > limit:
                yield from flush(min(overlap, limit - count))
            parts.append((path, "\n\n" + block.text))
            size += count
            trailing_prose = 0
            continue

        if not fixed and size + len(TOKEN_RE.findall(block.text)) > limit:
            yield from flush()
        end = 0
        for token in TOKEN_RE.finditer(block.text):
            if size == limit:
                yield from flush(overlap)
            prefix = "\n\n" if end == 0 else ""
            parts.append((path, prefix + block.text[end:token.end()]))
            size += 1
            trailing_prose += 1
            end = token.end()
    yield from flush()


def _digest(*fields: object) -> str:
    payload = json.dumps(fields, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def default_chunk_key(config: Config) -> str:
    """Identify the same snapshot and chunk settings across retrieval experiments."""
    corpus, version = config.corpus.name, config.corpus.version
    settings = config.chunking.model_dump()
    label = re.sub(r"[^\w.-]", "_", f"{corpus}-{version}")
    key = _digest(corpus, version, settings)[:12]
    return f"{label}-{settings['strategy']}-{key}"


@dataclass(frozen=True)
class IngestSummary:
    output_path: Path
    chunk_count: int
    avg_tokens: float
    tables_preserved: int
    code_blocks_preserved: int


def ingest(
    config: Config,
    *,
    input_path: Path | None = None,
    output_dir: Path = Path("data/processed"),
    run_chunk_key: str | None = None,
) -> IngestSummary:
    """Ingest one file or a directory of snapshots in stable relative-path order."""
    corpus, version = config.corpus.name, config.corpus.version
    source = input_path or Path("data/raw") / corpus / version
    root = source.parent if source.is_file() else source
    candidates = [source] if source.is_file() else source.rglob("*")
    files = sorted(
        (p for p in candidates if p.suffix.lower() in _EXTENSIONS and p.is_file()),
        key=lambda p: p.relative_to(root).as_posix(),
    )
    if not files:
        raise ValueError(f"No HTML or Markdown snapshots found in {source}")

    if run_chunk_key is None:
        run_chunk_key = default_chunk_key(config)
    if not re.fullmatch(r"[\w.-]+", run_chunk_key) or run_chunk_key in {".", ".."}:
        raise ValueError("run_chunk_key must be a filename without directories")
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / f"{run_chunk_key}.jsonl"
    indices: Counter[str] = Counter()
    counts: Counter[str] = Counter()
    total_tokens = 0
    # A malformed snapshot must not leave a partial run at the destination.
    with TemporaryDirectory(dir=output_dir) as workdir:
        pending = Path(workdir) / "chunks.jsonl"
        with pending.open("w", encoding="utf-8", newline="\n") as stream:
            for file in files:
                fallback = quote(file.relative_to(root).as_posix())
                url, blocks = _read_document(file, fallback)
                document = list(blocks)
                counts.update(block.kind for block in document)
                for path, content in _windows(document, config.chunking, url):
                    chunk = Chunk(
                        chunk_id=_digest(corpus, version, url, path, indices[url]),
                        corpus=corpus,
                        version=version,
                        doc_url=url,
                        heading_path=list(path),
                        content=content,
                    )
                    stream.write(chunk.model_dump_json() + "\n")
                    indices[url] += 1
                    total_tokens += chunk.token_estimate
        pending.replace(output)
    count = indices.total()
    return IngestSummary(
        output, count, total_tokens / count if count else 0.0, counts["table"], counts["code"]
    )
