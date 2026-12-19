from __future__ import annotations

import re
import sqlite3
from datetime import datetime
from pathlib import Path

from issuegate.chunking import Chunk
from issuegate.domain import Evidence
from issuegate.runtime import database_path


def _row_to_chunk(row: sqlite3.Row) -> Chunk:
    created_at = row["created_at"]
    return Chunk(
        id=row["chunk_id"],
        repository=row["repository"],
        source_type=row["source_type"],
        text=row["text"],
        path=row["path"],
        commit_sha=row["commit_sha"],
        issue_number=row["issue_number"],
        heading_path=row["heading_path"],
        symbol=row["symbol"],
        language=row["language"],
        chunk_index=row["chunk_index"],
        chunk_total=row["chunk_total"],
        content_hash=row["content_hash"],
        url=row["url"],
        line_start=row["line_start"],
        line_end=row["line_end"],
        created_at=datetime.fromisoformat(created_at) if created_at else None,
    )


# Schema version tracked via PRAGMA user_version. Each entry is a list of
# statements applied atomically (same connection) when its version exceeds the
# current user_version, then the version is bumped. Migrations must preserve
# user data; never rebuild or destructively change the FTS5 evidence tables.
SCHEMA_VERSION = 5

_MIGRATIONS: tuple[tuple[int, tuple[str, ...]], ...] = (
    (
        1,
        (
            """
            CREATE TABLE IF NOT EXISTS chunks(
                chunk_id TEXT NOT NULL,
                repository TEXT NOT NULL,
                source_type TEXT NOT NULL,
                path TEXT,
                symbol TEXT,
                heading_path TEXT,
                language TEXT,
                issue_number INTEGER,
                commit_sha TEXT,
                chunk_index INTEGER NOT NULL DEFAULT 0,
                chunk_total INTEGER NOT NULL DEFAULT 1,
                content_hash TEXT NOT NULL,
                url TEXT NOT NULL DEFAULT '',
                text TEXT NOT NULL DEFAULT '',
                line_start INTEGER,
                line_end INTEGER,
                created_at TEXT,
                PRIMARY KEY(chunk_id, repository)
            )
            """,
            "CREATE INDEX IF NOT EXISTS idx_chunks_repo_hash ON chunks(repository, content_hash)",
        ),
    ),
    (2, (
        "CREATE TABLE IF NOT EXISTS analysis_snapshots(analysis_id TEXT PRIMARY KEY, payload TEXT NOT NULL)",
        "CREATE TABLE IF NOT EXISTS human_reviews(review_id TEXT PRIMARY KEY, analysis_id TEXT NOT NULL, payload TEXT NOT NULL, version INTEGER NOT NULL DEFAULT 0)",
        "CREATE INDEX IF NOT EXISTS idx_reviews_analysis ON human_reviews(analysis_id)",
    )),
    (3, (
        """
        CREATE TABLE IF NOT EXISTS analysis_tasks(
            task_id TEXT PRIMARY KEY,
            idempotency_key TEXT NOT NULL UNIQUE,
            request_json TEXT NOT NULL,
            status TEXT NOT NULL CHECK(status IN ('queued', 'running', 'succeeded', 'failed', 'cancelled')),
            stage TEXT NOT NULL,
            model TEXT NOT NULL,
            submitted_at TEXT NOT NULL,
            started_at TEXT,
            finished_at TEXT,
            analysis_id TEXT,
            error_code TEXT,
            error_summary TEXT,
            attempt_counts_json TEXT NOT NULL DEFAULT '{}',
            diagnostics_json TEXT NOT NULL DEFAULT '{}'
        )
        """,
        "CREATE INDEX IF NOT EXISTS idx_analysis_tasks_queue ON analysis_tasks(status, submitted_at)",
    )),
    (4, (
        """
        CREATE TABLE analysis_tasks_v4(
            task_id TEXT PRIMARY KEY,
            idempotency_key TEXT NOT NULL UNIQUE,
            request_json TEXT NOT NULL,
            status TEXT NOT NULL CHECK(status IN ('queued', 'running', 'succeeded', 'failed', 'cancelled')),
            stage TEXT NOT NULL,
            model TEXT NOT NULL,
            submitted_at TEXT NOT NULL,
            started_at TEXT,
            finished_at TEXT,
            analysis_id TEXT,
            error_code TEXT,
            error_summary TEXT,
            attempt_counts_json TEXT NOT NULL DEFAULT '{}',
            diagnostics_json TEXT NOT NULL DEFAULT '{}'
        )
        """,
        """
        INSERT INTO analysis_tasks_v4(
            task_id, idempotency_key, request_json, status, stage, model, submitted_at,
            started_at, finished_at, analysis_id, error_code, error_summary,
            attempt_counts_json, diagnostics_json
        ) SELECT task_id, idempotency_key, request_json, status, stage, model, submitted_at,
            started_at, finished_at, analysis_id, error_code, error_summary,
            attempt_counts_json, diagnostics_json FROM analysis_tasks
        """,
        "DROP TABLE analysis_tasks",
        "ALTER TABLE analysis_tasks_v4 RENAME TO analysis_tasks",
        "CREATE INDEX idx_analysis_tasks_queue ON analysis_tasks(status, submitted_at)",
    )),
    (5, (
        """
        CREATE TABLE IF NOT EXISTS analysis_task_cancellations(
            idempotency_key TEXT PRIMARY KEY,
            requested_at TEXT NOT NULL
        )
        """,
        "CREATE INDEX IF NOT EXISTS idx_analysis_task_cancellations_requested ON analysis_task_cancellations(requested_at)",
    )),
)


class EvidenceStore:
    def __init__(self, path: str | Path | None = None):
        resolved = database_path() if path is None else Path(path).expanduser()
        resolved.parent.mkdir(parents=True, exist_ok=True)
        self.path = str(resolved)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path)
        connection.row_factory = sqlite3.Row
        return connection

    def _migrate(self, db: sqlite3.Connection) -> None:
        current = int(db.execute("PRAGMA user_version").fetchone()[0])
        for version, statements in _MIGRATIONS:
            if version <= current:
                continue
            for statement in statements:
                db.execute(statement)
            db.execute(f"PRAGMA user_version = {version}")

    def schema_version(self) -> int:
        with self._connect() as db:
            return int(db.execute("PRAGMA user_version").fetchone()[0])

    def _init_db(self) -> None:
        with self._connect() as db:
            db.execute("CREATE VIRTUAL TABLE IF NOT EXISTS evidence_fts USING fts5(id UNINDEXED, repository UNINDEXED, kind UNINDEXED, title, excerpt, url UNINDEXED, created_at UNINDEXED, tokenize='unicode61')")
            db.execute("CREATE TABLE IF NOT EXISTS evidence_flags(id TEXT NOT NULL, repository TEXT NOT NULL, verified_duplicate INTEGER NOT NULL DEFAULT 0, PRIMARY KEY(id, repository))")
            db.execute("CREATE TABLE IF NOT EXISTS evidence_meta(id TEXT NOT NULL, repository TEXT NOT NULL, path TEXT, line_start INTEGER, line_end INTEGER, commit_sha TEXT, retrieved_at TEXT, PRIMARY KEY(id, repository))")
            self._migrate(db)

    def upsert(self, evidence: Evidence) -> None:
        created_at = evidence.created_at.isoformat() if evidence.created_at else ""
        with self._connect() as db:
            db.execute("DELETE FROM evidence_fts WHERE id = ? AND repository = ?", (evidence.id, evidence.repository))
            db.execute("INSERT INTO evidence_fts(id, repository, kind, title, excerpt, url, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)", (evidence.id, evidence.repository, evidence.kind, evidence.title, evidence.excerpt, str(evidence.url), created_at))
            db.execute("INSERT INTO evidence_flags(id, repository, verified_duplicate) VALUES (?, ?, ?) ON CONFLICT(id, repository) DO UPDATE SET verified_duplicate = excluded.verified_duplicate", (evidence.id, evidence.repository, int(evidence.verified_duplicate)))
            retrieved_at = evidence.retrieved_at.isoformat() if evidence.retrieved_at else ""
            db.execute("INSERT INTO evidence_meta(id, repository, path, line_start, line_end, commit_sha, retrieved_at) VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT(id, repository) DO UPDATE SET path=excluded.path, line_start=excluded.line_start, line_end=excluded.line_end, commit_sha=excluded.commit_sha, retrieved_at=excluded.retrieved_at", (evidence.id, evidence.repository, evidence.path, evidence.line_start, evidence.line_end, evidence.commit_sha, retrieved_at))

    def search(self, repository: str, query: str, kind: str | None = None, cutoff: datetime | None = None, limit: int = 5) -> list[Evidence]:
        tokens = re.findall(r"[\w\u4e00-\u9fff]+", query.lower(), flags=re.UNICODE)
        if not tokens:
            return []
        match = " OR ".join(f'"{token}"' for token in tokens[:12])
        sql = "SELECT evidence_fts.*, bm25(evidence_fts) AS rank, COALESCE((SELECT verified_duplicate FROM evidence_flags WHERE evidence_flags.id = evidence_fts.id AND evidence_flags.repository = evidence_fts.repository), 0) AS verified_duplicate, (SELECT path FROM evidence_meta WHERE evidence_meta.id=evidence_fts.id AND evidence_meta.repository=evidence_fts.repository) AS path, (SELECT line_start FROM evidence_meta WHERE evidence_meta.id=evidence_fts.id AND evidence_meta.repository=evidence_fts.repository) AS line_start, (SELECT line_end FROM evidence_meta WHERE evidence_meta.id=evidence_fts.id AND evidence_meta.repository=evidence_fts.repository) AS line_end, (SELECT commit_sha FROM evidence_meta WHERE evidence_meta.id=evidence_fts.id AND evidence_meta.repository=evidence_fts.repository) AS commit_sha, (SELECT retrieved_at FROM evidence_meta WHERE evidence_meta.id=evidence_fts.id AND evidence_meta.repository=evidence_fts.repository) AS retrieved_at FROM evidence_fts WHERE evidence_fts MATCH ? AND evidence_fts.repository = ?"
        params: list[object] = [match, repository]
        if kind:
            sql += " AND evidence_fts.kind = ?"
            params.append(kind)
        if cutoff:
            sql += " AND (evidence_fts.created_at = '' OR evidence_fts.created_at <= ?)"
            params.append(cutoff.isoformat())
        sql += " ORDER BY rank LIMIT ?"
        params.append(limit)
        with self._connect() as db:
            rows = db.execute(sql, params).fetchall()
        return [Evidence(id=row["id"], repository=row["repository"], kind=row["kind"], title=row["title"], excerpt=row["excerpt"], url=row["url"], created_at=row["created_at"] or None, score=float(-row["rank"]), verified_duplicate=bool(row["verified_duplicate"]), path=row["path"], line_start=row["line_start"], line_end=row["line_end"], commit_sha=row["commit_sha"], retrieved_at=row["retrieved_at"] or None) for row in rows]

    def get_evidence(self, repository: str, evidence_id: str) -> Evidence | None:
        sql = (
            "SELECT evidence_fts.*, "
            "COALESCE((SELECT verified_duplicate FROM evidence_flags WHERE evidence_flags.id = evidence_fts.id AND evidence_flags.repository = evidence_fts.repository), 0) AS verified_duplicate, "
            "(SELECT path FROM evidence_meta WHERE evidence_meta.id=evidence_fts.id AND evidence_meta.repository=evidence_fts.repository) AS path, "
            "(SELECT line_start FROM evidence_meta WHERE evidence_meta.id=evidence_fts.id AND evidence_meta.repository=evidence_fts.repository) AS line_start, "
            "(SELECT line_end FROM evidence_meta WHERE evidence_meta.id=evidence_fts.id AND evidence_meta.repository=evidence_fts.repository) AS line_end, "
            "(SELECT commit_sha FROM evidence_meta WHERE evidence_meta.id=evidence_fts.id AND evidence_meta.repository=evidence_fts.repository) AS commit_sha, "
            "(SELECT retrieved_at FROM evidence_meta WHERE evidence_meta.id=evidence_fts.id AND evidence_meta.repository=evidence_fts.repository) AS retrieved_at "
            "FROM evidence_fts WHERE evidence_fts.id = ? AND evidence_fts.repository = ?"
        )
        with self._connect() as db:
            row = db.execute(sql, (evidence_id, repository)).fetchone()
        if row is None:
            return None
        return Evidence(
            id=row["id"], repository=row["repository"], kind=row["kind"], title=row["title"],
            excerpt=row["excerpt"], url=row["url"], created_at=row["created_at"] or None,
            verified_duplicate=bool(row["verified_duplicate"]), path=row["path"],
            line_start=row["line_start"], line_end=row["line_end"],
            commit_sha=row["commit_sha"], retrieved_at=row["retrieved_at"] or None,
        )

    def count(self, repository: str) -> int:
        with self._connect() as db:
            return int(db.execute("SELECT count(*) FROM evidence_fts WHERE repository = ?", (repository,)).fetchone()[0])

    def upsert_chunk(self, chunk: Chunk) -> None:
        created_at = chunk.created_at.isoformat() if chunk.created_at else None
        with self._connect() as db:
            db.execute(
                """
                INSERT INTO chunks(chunk_id, repository, source_type, path, symbol,
                    heading_path, language, issue_number, commit_sha, chunk_index,
                    chunk_total, content_hash, url, text, line_start, line_end, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(chunk_id, repository) DO UPDATE SET
                    source_type=excluded.source_type, path=excluded.path, symbol=excluded.symbol,
                    heading_path=excluded.heading_path, language=excluded.language,
                    issue_number=excluded.issue_number, commit_sha=excluded.commit_sha,
                    chunk_index=excluded.chunk_index, chunk_total=excluded.chunk_total,
                    content_hash=excluded.content_hash, url=excluded.url, text=excluded.text,
                    line_start=excluded.line_start, line_end=excluded.line_end,
                    created_at=excluded.created_at
                """,
                (chunk.id, chunk.repository, chunk.source_type, chunk.path, chunk.symbol,
                 chunk.heading_path, chunk.language, chunk.issue_number, chunk.commit_sha,
                 chunk.chunk_index, chunk.chunk_total, chunk.content_hash, chunk.url,
                 chunk.text, chunk.line_start, chunk.line_end, created_at),
            )

    def get_chunk_meta(self, repository: str, chunk_id: str) -> Chunk | None:
        with self._connect() as db:
            row = db.execute(
                "SELECT * FROM chunks WHERE chunk_id = ? AND repository = ?",
                (chunk_id, repository),
            ).fetchone()
        return _row_to_chunk(row) if row else None

    def get_chunks(self, repository: str, chunk_ids: list[str]) -> list[Chunk]:
        if not chunk_ids:
            return []
        placeholders = ",".join("?" for _ in chunk_ids)
        with self._connect() as db:
            rows = db.execute(
                f"SELECT * FROM chunks WHERE repository = ? AND chunk_id IN ({placeholders})",
                [repository, *chunk_ids],
            ).fetchall()
        return [_row_to_chunk(row) for row in rows]

    def existing_content_hashes(self, repository: str) -> set[str]:
        with self._connect() as db:
            rows = db.execute(
                "SELECT content_hash FROM chunks WHERE repository = ?", (repository,)
            ).fetchall()
        return {row["content_hash"] for row in rows}
