from __future__ import annotations

import ast
import hashlib
import re
from dataclasses import dataclass
from datetime import datetime
from typing import Literal

SourceType = Literal[
    "readme", "docs", "issue", "comment", "discussion", "code", "config"
]

# Soft ceiling for a single chunk, in characters. Chunkers aim to stay under
# this by splitting on the most meaningful boundary available (heading,
# function/class, top-level config section) before falling back to paragraphs
# or lines.
MAX_CHUNK_CHARS = 2000

_SLUG_RE = re.compile(r"[^A-Za-z0-9]+")


def _slug(value: str) -> str:
    return _SLUG_RE.sub("-", value).strip("-").lower() or "chunk"


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _locator_hash(*parts: str | None) -> str:
    joined = ":".join(part or "" for part in parts)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()[:8]


@dataclass(frozen=True)
class Chunk:
    id: str
    repository: str
    source_type: SourceType
    text: str
    path: str | None = None
    commit_sha: str | None = None
    issue_number: int | None = None
    heading_path: str | None = None
    symbol: str | None = None
    language: str | None = None
    chunk_index: int = 0
    chunk_total: int = 1
    content_hash: str = ""
    url: str = ""
    line_start: int | None = None
    line_end: int | None = None
    created_at: datetime | None = None


def _make_chunks(
    *,
    repository: str,
    source_type: SourceType,
    pieces: list[str],
    path: str | None = None,
    commit_sha: str | None = None,
    issue_number: int | None = None,
    heading_paths: list[str] | None = None,
    symbols: list[str] | None = None,
    language: str | None = None,
    url: str = "",
    created_at: datetime | None = None,
    line_starts: list[int] | None = None,
) -> list[Chunk]:
    total = len(pieces)
    chunks: list[Chunk] = []
    for index, text in enumerate(pieces):
        content_hash = _hash(text)
        locator = _locator_hash(
            path,
            commit_sha,
            heading_paths[index] if heading_paths else None,
            symbols[index] if symbols else None,
        )
        base = path or (heading_paths[index] if heading_paths else None) or (symbols[index] if symbols else None) or source_type
        chunk_id = f"{source_type}-{_slug(base)}-{locator}-c{index}"
        chunks.append(
            Chunk(
                id=chunk_id,
                repository=repository,
                source_type=source_type,
                text=text,
                path=path,
                commit_sha=commit_sha,
                issue_number=issue_number,
                heading_path=heading_paths[index] if heading_paths else None,
                symbol=symbols[index] if symbols else None,
                language=language,
                chunk_index=index,
                chunk_total=total,
                content_hash=content_hash,
                url=url,
                line_start=line_starts[index] if line_starts else None,
                line_end=(
                    line_starts[index] + text.count("\n")
                    if line_starts and line_starts[index] is not None
                    else None
                ),
                created_at=created_at,
            )
        )
    return chunks


def _split_oversized(pieces: list[str], *, overlap: int = 0) -> list[str]:
    """Split pieces that exceed MAX_CHUNK_CHARS on paragraph boundaries."""
    result: list[str] = []
    for piece in pieces:
        if len(piece) <= MAX_CHUNK_CHARS:
            result.append(piece)
            continue
        paragraphs = re.split(r"\n\s*\n", piece)
        buffer = ""
        for paragraph in paragraphs:
            if len(buffer) + len(paragraph) + 2 > MAX_CHUNK_CHARS and buffer:
                result.append(buffer)
                buffer = paragraph
            else:
                buffer = f"{buffer}\n\n{paragraph}".strip()
        if buffer:
            result.append(buffer)
    return result


# ---- Markdown ----

_HEADING_RE = re.compile(r"^(#{1,3})\s+(.+?)\s*#*\s*$")
_FENCE_RE = re.compile(r"^```")


def _split_markdown_blocks(text: str) -> list[tuple[int, str | None, str]]:
    """Yield (heading_level, heading_text, block) without splitting fenced code.

    Returns blocks in document order; each block is (level, heading, body)
    where heading is None for the preamble before any heading.
    """
    lines = text.splitlines()
    blocks: list[tuple[int, str | None, str]] = []
    current_level: int | None = None
    current_heading: str | None = None
    current_lines: list[str] = []
    in_fence = False

    def flush() -> None:
        if current_lines:
            blocks.append((current_level or 0, current_heading, "\n".join(current_lines)))

    for line in lines:
        stripped = line.strip()
        if _FENCE_RE.match(stripped):
            in_fence = not in_fence
            current_lines.append(line)
            continue
        if not in_fence:
            match = _HEADING_RE.match(line)
            if match:
                flush()
                current_level = len(match.group(1))
                current_heading = match.group(2).strip()
                current_lines = []
                continue
        current_lines.append(line)
    flush()
    return blocks


def chunk_markdown(text: str, path: str, **kw: object) -> list[Chunk]:
    repository = str(kw.get("repository", ""))
    url = str(kw.get("url", ""))
    commit_sha = kw.get("commit_sha") if isinstance(kw.get("commit_sha"), str) else None
    created_at = kw.get("created_at") if isinstance(kw.get("created_at"), datetime) else None

    blocks = _split_markdown_blocks(text)
    pieces: list[str] = []
    heading_paths: list[str] = []
    heading_stack: list[str] = []
    for level, heading, body in blocks:
        if heading:
            heading_stack = heading_stack[: max(0, level - 1)] + [heading]
        else:
            heading_stack = []
        if not body.strip():
            continue
        sub = _split_oversized([body])
        pieces.extend(sub)
        heading_paths.extend([" / ".join(heading_stack)] * len(sub))
    if not pieces:
        return []
    return _make_chunks(
        repository=repository,
        source_type="docs",
        pieces=pieces,
        path=path,
        commit_sha=commit_sha,
        heading_paths=heading_paths,
        url=url,
        created_at=created_at,
    )


# ---- Code ----

def _python_symbol(node: ast.AST) -> str | None:
    if isinstance(node, ast.ClassDef):
        return node.name
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return node.name
    return None


def _iter_python_top_level(text: str) -> list[tuple[int, int, str | None]]:
    """Return (line_start, line_end, symbol) for top-level defs/classes."""
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return []
    out: list[tuple[int, int, str | None]] = []
    for node in tree.body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            symbol = _python_symbol(node)
            if symbol is not None and getattr(node, "end_lineno", None):
                out.append((node.lineno, node.end_lineno, symbol))
    return out


def chunk_code(text: str, path: str, language: str = "python", **kw: object) -> list[Chunk]:
    repository = str(kw.get("repository", ""))
    url = str(kw.get("url", ""))
    commit_sha = kw.get("commit_sha") if isinstance(kw.get("commit_sha"), str) else None
    created_at = kw.get("created_at") if isinstance(kw.get("created_at"), datetime) else None

    lines = text.splitlines(keepends=True)
    spans: list[tuple[int, int, str | None]] = []
    if language == "python":
        spans = _iter_python_top_level(text)

    if spans:
        pieces: list[str] = []
        symbols: list[str] = []
        line_starts: list[int] = []
        for start, end, symbol in spans:
            piece = "".join(lines[start - 1 : end])
            for sub in _split_oversized([piece]):
                pieces.append(sub)
                symbols.append(symbol or path)
                line_starts.append(start)
        return _make_chunks(
            repository=repository,
            source_type="code",
            pieces=pieces,
            path=path,
            commit_sha=commit_sha,
            symbols=symbols,
            language=language,
            url=url,
            created_at=created_at,
            line_starts=line_starts,
        )

    # Fallback: no parseable top-level symbols — chunk the whole file. Line
    # numbers are only tracked for the single-piece case; oversized splits are
    # best-effort and leave line_start/line_end unset.
    pieces = _split_oversized([text])
    line_starts = [1] + [None] * (len(pieces) - 1)
    return _make_chunks(
        repository=repository,
        source_type="code",
        pieces=pieces,
        path=path,
        commit_sha=commit_sha,
        language=language,
        url=url,
        created_at=created_at,
        line_starts=line_starts,
    )


# ---- Config ----

def _split_config_sections(text: str, path: str) -> list[str]:
    suffix = path.rsplit(".", 1)[-1].lower() if "." in path else ""
    if suffix in {"toml", "ini", "cfg", "conf"}:
        # Split on [section] headers.
        lines = text.splitlines(keepends=True)
        sections: list[str] = []
        buffer = ""
        for line in lines:
            if re.match(r"^\s*\[[^\]]+\]\s*(?:#.*)?$", line):
                if buffer.strip():
                    sections.append(buffer)
                buffer = line
            else:
                buffer += line
        if buffer.strip():
            sections.append(buffer)
        return _split_oversized(sections or [text])

    if suffix in {"json"}:
        try:
            import json

            data = json.loads(text)
            if isinstance(data, dict):
                return _split_oversized(
                    [json.dumps({key: value}, ensure_ascii=False, indent=2) for key, value in data.items()]
                    or [text]
                )
        except ValueError:
            pass
        return _split_oversized([text])

    # YAML / other: split on top-level keys (lines without leading space).
    lines = text.splitlines(keepends=True)
    sections: list[str] = []
    buffer = ""
    for line in lines:
        if re.match(r"^\S", line) and buffer:
            sections.append(buffer)
            buffer = line
        else:
            buffer += line
    if buffer.strip():
        sections.append(buffer)
    return _split_oversized(sections or [text])


def chunk_config(text: str, path: str, **kw: object) -> list[Chunk]:
    repository = str(kw.get("repository", ""))
    url = str(kw.get("url", ""))
    commit_sha = kw.get("commit_sha") if isinstance(kw.get("commit_sha"), str) else None
    created_at = kw.get("created_at") if isinstance(kw.get("created_at"), datetime) else None
    pieces = _split_config_sections(text, path)
    return _make_chunks(
        repository=repository,
        source_type="config",
        pieces=pieces,
        path=path,
        commit_sha=commit_sha,
        url=url,
        created_at=created_at,
    )


# ---- Dispatcher ----

def chunk_text(
    text: str,
    source_type: SourceType,
    **kw: object,
) -> list[Chunk]:
    path = kw.get("path") if isinstance(kw.get("path"), str) else None
    language = kw.get("language") if isinstance(kw.get("language"), str) else None
    repository = str(kw.get("repository", ""))
    url = str(kw.get("url", ""))
    commit_sha = kw.get("commit_sha") if isinstance(kw.get("commit_sha"), str) else None
    issue_number = kw.get("issue_number") if isinstance(kw.get("issue_number"), int) else None
    created_at = kw.get("created_at") if isinstance(kw.get("created_at"), datetime) else None

    if source_type in {"readme", "docs", "issue", "comment", "discussion"}:
        if source_type in {"issue", "comment", "discussion"}:
            pieces = _split_oversized([text])
            return _make_chunks(
                repository=repository,
                source_type=source_type,
                pieces=pieces,
                path=path,
                commit_sha=commit_sha,
                issue_number=issue_number,
                url=url,
                created_at=created_at,
            )
        return chunk_markdown(text, path or "", repository=repository, url=url, commit_sha=commit_sha, created_at=created_at)
    if source_type == "code":
        return chunk_code(text, path or "", language or "python", repository=repository, url=url, commit_sha=commit_sha, created_at=created_at)
    if source_type == "config":
        return chunk_config(text, path or "", repository=repository, url=url, commit_sha=commit_sha, created_at=created_at)
    pieces = _split_oversized([text])
    return _make_chunks(repository=repository, source_type=source_type, pieces=pieces, path=path, commit_sha=commit_sha, issue_number=issue_number, url=url, created_at=created_at)
