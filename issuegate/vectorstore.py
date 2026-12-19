from __future__ import annotations

import logging
import sqlite3
import struct
from dataclasses import dataclass
from datetime import datetime
from typing import Protocol

import numpy as np

from issuegate.embedding import EMBEDDING_DIM, normalize

logger = logging.getLogger(__name__)


@dataclass
class VectorItem:
    chunk_id: str
    repository: str
    kind: str
    evidence_id: str
    content_hash: str
    vector: list[float]
    created_at: datetime | None = None


@dataclass
class VectorHit:
    chunk_id: str
    score: float  # cosine similarity in [-1, 1]
    evidence_id: str


class VectorStore(Protocol):
    def add(self, items: list[VectorItem]) -> None: ...

    def search(
        self,
        query: list[float],
        *,
        repository: str,
        kind: str | None = None,
        cutoff: datetime | None = None,
        k: int = 20,
    ) -> list[VectorHit]: ...

    def contains(self, hashes: set[str]) -> set[str]: ...

    def smoke_test(self) -> bool: ...


def _f32_blob(vector: list[float]) -> bytes:
    return struct.pack(f"{len(vector)}f", *vector)


def _before_cutoff(created: datetime | None, cutoff: datetime | None) -> bool:
    if cutoff is None or created is None:
        return True
    try:
        return created <= cutoff
    except TypeError:
        # Mixed naive/aware datetimes — never a valid state in this system,
        # so treat as "do not filter" rather than crash.
        return True


def _cosine_from_l2(distance: float) -> float:
    # vec0 reports Euclidean L2. Stored vectors are unit length, so
    # cos = 1 - d^2 / 2.
    return 1.0 - (distance * distance) / 2.0


class SqliteVecStore:
    """sqlite-vec backed store (vec0 table + vec_meta side table keyed by rowid)."""

    def __init__(self, path: str, dim: int = EMBEDDING_DIM):
        self.path = path
        self.dim = dim
        self._init()

    def _connect(self) -> sqlite3.Connection:
        import sqlite_vec

        connection = sqlite3.connect(self.path)
        connection.row_factory = sqlite3.Row
        connection.enable_load_extension(True)
        sqlite_vec.load(connection)
        return connection

    def _init(self) -> None:
        with self._connect() as db:
            db.execute(f"CREATE VIRTUAL TABLE IF NOT EXISTS vec_chunks USING vec0(embedding float[{self.dim}])")
            db.execute(
                "CREATE TABLE IF NOT EXISTS vec_meta("
                "rowid INTEGER PRIMARY KEY, chunk_id TEXT NOT NULL, repository TEXT NOT NULL, "
                "kind TEXT NOT NULL, evidence_id TEXT NOT NULL, created_at TEXT, content_hash TEXT NOT NULL)"
            )
            db.execute("CREATE INDEX IF NOT EXISTS idx_vec_meta_repo ON vec_meta(repository)")

    def add(self, items: list[VectorItem]) -> None:
        with self._connect() as db:
            for item in items:
                vector = normalize(item.vector)
                cursor = db.execute(
                    "INSERT INTO vec_chunks(rowid, embedding) VALUES (NULL, ?)",
                    (_f32_blob(vector),),
                )
                rowid = cursor.lastrowid
                db.execute(
                    "INSERT INTO vec_meta(rowid, chunk_id, repository, kind, evidence_id, created_at, content_hash) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (
                        rowid,
                        item.chunk_id,
                        item.repository,
                        item.kind,
                        item.evidence_id,
                        item.created_at.isoformat() if item.created_at else None,
                        item.content_hash,
                    ),
                )

    def search(
        self,
        query: list[float],
        *,
        repository: str,
        kind: str | None = None,
        cutoff: datetime | None = None,
        k: int = 20,
    ) -> list[VectorHit]:
        query_vec = normalize(query)
        # Oversample then filter so repository/kind/cutoff don't starve KNN to
        # below k results.
        fetch_k = max(k * 3, k)
        with self._connect() as db:
            rows = db.execute(
                "SELECT rowid, distance FROM vec_chunks WHERE embedding MATCH ? AND k = ?",
                (_f32_blob(query_vec), fetch_k),
            ).fetchall()
        if not rows:
            return []
        rowids = [row["rowid"] for row in rows]
        distance_by_row = {row["rowid"]: row["distance"] for row in rows}
        placeholders = ",".join("?" for _ in rowids)
        with self._connect() as db:
            meta_rows = db.execute(
                f"SELECT rowid, chunk_id, repository, kind, evidence_id, created_at FROM vec_meta "
                f"WHERE rowid IN ({placeholders})",
                rowids,
            ).fetchall()
        hits: list[VectorHit] = []
        for meta in meta_rows:
            if meta["repository"] != repository:
                continue
            if kind is not None and meta["kind"] != kind:
                continue
            created = datetime.fromisoformat(meta["created_at"]) if meta["created_at"] else None
            if not _before_cutoff(created, cutoff):
                continue
            hits.append(
                VectorHit(
                    chunk_id=meta["chunk_id"],
                    score=_cosine_from_l2(distance_by_row[meta["rowid"]]),
                    evidence_id=meta["evidence_id"],
                )
            )
        hits.sort(key=lambda hit: -hit.score)
        return hits[:k]

    def contains(self, hashes: set[str]) -> set[str]:
        if not hashes:
            return set()
        placeholders = ",".join("?" for _ in hashes)
        with self._connect() as db:
            rows = db.execute(
                f"SELECT content_hash FROM vec_meta WHERE content_hash IN ({placeholders})",
                list(hashes),
            ).fetchall()
        return {row["content_hash"] for row in rows}

    def smoke_test(self) -> bool:
        try:
            with self._connect() as db:
                db.execute("CREATE VIRTUAL TABLE IF NOT EXISTS _vec_smoke USING vec0(v float[4])")
                db.execute("INSERT INTO _vec_smoke(rowid, v) VALUES (1, ?)", (_f32_blob([1.0, 0.0, 0.0, 0.0]),))
                rows = db.execute(
                    "SELECT rowid FROM _vec_smoke WHERE v MATCH ? AND k = 1",
                    (_f32_blob([1.0, 0.0, 0.0, 0.0]),),
                ).fetchall()
                db.execute("DROP TABLE _vec_smoke")
                return bool(rows)
        except Exception as exc:  # noqa: BLE001
            logger.warning("sqlite-vec smoke test failed: %s", exc)
            return False


class NumpyVectorStore:
    """In-memory numpy brute-force cosine fallback."""

    def __init__(self, dim: int = EMBEDDING_DIM):
        self.dim = dim
        self._items: list[VectorItem] = []
        self._vectors: list[np.ndarray] = []
        self._hashes: set[str] = set()

    def add(self, items: list[VectorItem]) -> None:
        for item in items:
            self._items.append(item)
            self._vectors.append(np.asarray(normalize(item.vector), dtype=np.float32))
            self._hashes.add(item.content_hash)

    def search(
        self,
        query: list[float],
        *,
        repository: str,
        kind: str | None = None,
        cutoff: datetime | None = None,
        k: int = 20,
    ) -> list[VectorHit]:
        query_vec = np.asarray(normalize(query), dtype=np.float32)
        candidates: list[tuple[int, VectorItem, np.ndarray]] = []
        for index, item in enumerate(self._items):
            if item.repository != repository:
                continue
            if kind is not None and item.kind != kind:
                continue
            if not _before_cutoff(item.created_at, cutoff):
                continue
            candidates.append((index, item, self._vectors[index]))
        if not candidates:
            return []
        matrix = np.stack([vec for _, _, vec in candidates])
        scores = matrix @ query_vec
        order = np.argsort(-scores)[:k]
        return [
            VectorHit(
                chunk_id=candidates[i][1].chunk_id,
                score=float(scores[i]),
                evidence_id=candidates[i][1].evidence_id,
            )
            for i in order
        ]

    def contains(self, hashes: set[str]) -> set[str]:
        return self._hashes & hashes

    def smoke_test(self) -> bool:
        return True


def get_vector_store(path: str, dim: int = EMBEDDING_DIM) -> VectorStore:
    """Return a SqliteVecStore, falling back to NumpyVectorStore on any failure."""
    try:
        store = SqliteVecStore(path, dim=dim)
        if store.smoke_test():
            return store
        logger.warning("sqlite-vec smoke test failed; falling back to NumpyVectorStore")
    except Exception as exc:  # noqa: BLE001
        logger.warning("sqlite-vec unavailable (%s); falling back to NumpyVectorStore", exc)
    return NumpyVectorStore(dim=dim)
