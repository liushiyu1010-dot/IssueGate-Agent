import sqlite3

from issuegate.store import EvidenceStore, SCHEMA_VERSION


CHUNK_COLUMNS = {
    "chunk_id", "repository", "source_type", "path", "symbol",
    "heading_path", "language", "issue_number", "commit_sha",
    "chunk_index", "chunk_total", "content_hash", "url", "text",
    "line_start", "line_end", "created_at",
}


def _columns(db_path, table: str) -> set[str]:
    db = sqlite3.connect(db_path)
    try:
        rows = db.execute(f"PRAGMA table_info({table})").fetchall()
        return {row[1] for row in rows}
    finally:
        db.close()


def test_fresh_db_creates_chunks_table_and_bumps_version(tmp_path):
    store = EvidenceStore(tmp_path / "index.db")

    assert store.schema_version() == SCHEMA_VERSION
    assert CHUNK_COLUMNS <= _columns(store.path, "chunks")


def test_migration_is_idempotent(tmp_path):
    path = tmp_path / "index.db"
    first = EvidenceStore(path)
    second = EvidenceStore(path)

    assert first.schema_version() == SCHEMA_VERSION
    assert second.schema_version() == SCHEMA_VERSION
    assert CHUNK_COLUMNS <= _columns(path, "chunks")


def test_migration_preserves_existing_fts_data(tmp_path):
    path = tmp_path / "legacy.db"
    db = sqlite3.connect(path)
    db.execute("CREATE VIRTUAL TABLE evidence_fts USING fts5(id UNINDEXED, repository UNINDEXED, kind UNINDEXED, title, excerpt, url UNINDEXED, created_at UNINDEXED, tokenize='unicode61')")
    db.execute(
        "INSERT INTO evidence_fts(id, repository, kind, title, excerpt, url, created_at) "
        "VALUES ('old', 'a/b', 'issue', 'Export crash', 'CSV export fails', "
        "'https://github.com/a/b/issues/1', '2025-01-01T00:00:00+00:00')"
    )
    db.commit()
    db.close()

    store = EvidenceStore(path)

    assert store.schema_version() == SCHEMA_VERSION
    assert CHUNK_COLUMNS <= _columns(path, "chunks")
    found = store.search("a/b", "export crash")
    assert [item.id for item in found] == ["old"]


def test_migration_is_repeatable_across_reopen(tmp_path):
    path = tmp_path / "index.db"
    for _ in range(3):
        store = EvidenceStore(path)
        assert store.schema_version() == SCHEMA_VERSION
