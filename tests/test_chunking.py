from datetime import datetime, timezone

from issuegate.chunking import (
    chunk_code,
    chunk_config,
    chunk_markdown,
    chunk_text,
)
from issuegate.store import EvidenceStore


MD = """# Overview

Intro paragraph.

## Install

```python
pip install issuegate
```

## Usage

Some usage text.
"""


def test_chunk_markdown_splits_on_headings():
    chunks = chunk_markdown(MD, "docs/readme.md", repository="a/b")
    assert len(chunks) >= 3
    headings = {chunk.heading_path for chunk in chunks}
    assert "Overview" in headings
    assert any("Install" in (heading or "") for heading in headings)


def test_chunk_markdown_keeps_code_block_intact():
    chunks = chunk_markdown(MD, "docs/readme.md", repository="a/b")
    install = next(chunk for chunk in chunks if "Install" in (chunk.heading_path or ""))
    assert "```python" in install.text
    assert "pip install issuegate" in install.text
    assert "```" in install.text


def test_chunk_markdown_heading_path_accumulates():
    md = "# A\n\n## B\n\ntext under B\n"
    chunks = chunk_markdown(md, "docs/x.md", repository="a/b")
    assert any(chunk.heading_path == "A / B" for chunk in chunks)


def test_chunk_code_splits_python_functions():
    code = "import os\n\n\ndef foo():\n    return 1\n\n\nclass Bar:\n    def baz(self):\n        return 2\n"
    chunks = chunk_code(code, "src/mod.py", "python", repository="a/b")
    symbols = {chunk.symbol for chunk in chunks}
    assert "foo" in symbols
    assert "Bar" in symbols
    for chunk in chunks:
        if chunk.symbol == "foo":
            assert chunk.line_start == 4


def test_chunk_code_fallback_without_ast():
    chunks = chunk_code("not valid python (((\n", "src/broken.py", "python", repository="a/b")
    assert len(chunks) == 1


def test_chunk_code_fallback_oversized_leaves_later_line_numbers_unset():
    # A symbol-less Python file larger than MAX_CHUNK_CHARS falls into the
    # fallback path and splits into several pieces; line numbers are only known
    # for the first piece and must stay None (not crash) for the rest.
    para = "x = 1\ny = 2\nz = 3\n"
    text = "\n\n".join([para] * 150)
    chunks = chunk_code(text, "src/data.py", "python", repository="a/b")
    assert len(chunks) > 1
    assert chunks[0].line_start == 1
    assert chunks[0].line_end is not None
    for chunk in chunks[1:]:
        assert chunk.line_start is None
        assert chunk.line_end is None


def test_chunk_config_toml_sections():
    toml = "[project]\nname = \"x\"\n\n[project.urls]\nhome = \"https://x\"\n"
    chunks = chunk_config(toml, "pyproject.toml", repository="a/b")
    assert len(chunks) == 2


def test_chunk_config_json_top_level_keys():
    payload = '{"a": 1, "b": {"c": 2}}'
    chunks = chunk_config(payload, "config.json", repository="a/b")
    assert len(chunks) == 2


def test_chunk_ids_are_stable_and_deterministic():
    first = chunk_markdown(MD, "docs/readme.md", repository="a/b")
    second = chunk_markdown(MD, "docs/readme.md", repository="a/b")
    assert [c.id for c in first] == [c.id for c in second]


def test_chunk_content_hash_detects_change():
    a = chunk_text("hello world", "issue", repository="a/b", issue_number=1)[0]
    b = chunk_text("hello world!", "issue", repository="a/b", issue_number=1)[0]
    assert a.content_hash != b.content_hash


def test_chunk_index_and_total_assigned():
    chunks = chunk_markdown(MD, "docs/readme.md", repository="a/b")
    assert chunks[0].chunk_index == 0
    assert chunks[0].chunk_total == len(chunks)
    assert chunks[-1].chunk_index == len(chunks) - 1


def test_chunk_text_dispatches_issue():
    chunks = chunk_text("body text", "issue", repository="a/b", issue_number=5)
    assert chunks[0].source_type == "issue"
    assert chunks[0].issue_number == 5


def test_chunk_store_round_trip(tmp_path):
    store = EvidenceStore(tmp_path / "index.db")
    chunks = chunk_markdown(MD, "docs/readme.md", repository="a/b", created_at=datetime(2026, 1, 1, tzinfo=timezone.utc))
    for chunk in chunks:
        store.upsert_chunk(chunk)

    assert store.existing_content_hashes("a/b") == {c.content_hash for c in chunks}

    meta = store.get_chunk_meta("a/b", chunks[0].id)
    assert meta is not None
    assert meta.text == chunks[0].text
    assert meta.content_hash == chunks[0].content_hash

    hydrated = store.get_chunks("a/b", [c.id for c in chunks])
    assert {c.id for c in hydrated} == {c.id for c in chunks}
