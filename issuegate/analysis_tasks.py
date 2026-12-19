from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict

from issuegate.store import EvidenceStore


TaskStatus = Literal["queued", "running", "succeeded", "failed", "cancelled"]
MAX_EARLY_CANCELLATION_MARKERS = 10_000
EARLY_CANCELLATION_TTL = timedelta(days=30)
CANCELLED_SUMMARY = "用户已取消本次在线分析。"


class AnalysisTask(BaseModel):
    model_config = ConfigDict(frozen=True)

    task_id: str
    idempotency_key: str
    request: dict[str, object]
    status: TaskStatus
    stage: str
    model: str
    submitted_at: str
    started_at: str | None = None
    finished_at: str | None = None
    analysis_id: str | None = None
    error_code: str | None = None
    error_summary: str | None = None
    attempt_counts: dict[str, int]
    diagnostics: dict[str, object]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json_object(value: str) -> dict:
    decoded = json.loads(value or "{}")
    return decoded if isinstance(decoded, dict) else {}


def _task_from_row(row: sqlite3.Row) -> AnalysisTask:
    return AnalysisTask(
        task_id=row["task_id"],
        idempotency_key=row["idempotency_key"],
        request=_json_object(row["request_json"]),
        status=row["status"],
        stage=row["stage"],
        model=row["model"],
        submitted_at=row["submitted_at"],
        started_at=row["started_at"],
        finished_at=row["finished_at"],
        analysis_id=row["analysis_id"],
        error_code=row["error_code"],
        error_summary=row["error_summary"],
        attempt_counts=_json_object(row["attempt_counts_json"]),
        diagnostics=_json_object(row["diagnostics_json"]),
    )


class AnalysisTaskStore(EvidenceStore):
    """Durable, idempotent queue metadata stored beside analysis snapshots."""

    def create(
        self,
        idempotency_key: str,
        request: dict[str, object],
        *,
        max_queued: int,
    ) -> tuple[AnalysisTask, bool] | None:
        # Persist only the public request fields needed to resume the analysis.
        safe_request = {
            key: request[key]
            for key in ("issue_url", "model")
            if key in request and isinstance(request[key], (str, type(None)))
        }
        model = safe_request.get("model")
        if not isinstance(safe_request.get("issue_url"), str) or not isinstance(model, str) or not model:
            raise ValueError("analysis task requires issue_url and model")
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            existing = db.execute(
                "SELECT * FROM analysis_tasks WHERE idempotency_key = ?", (idempotency_key,)
            ).fetchone()
            if existing is not None:
                return _task_from_row(existing), False
            expiry = (datetime.now(timezone.utc) - EARLY_CANCELLATION_TTL).isoformat()
            db.execute("DELETE FROM analysis_task_cancellations WHERE requested_at < ?", (expiry,))
            cancelled_early = db.execute(
                "SELECT 1 FROM analysis_task_cancellations WHERE idempotency_key = ?", (idempotency_key,)
            ).fetchone() is not None
            if not cancelled_early:
                queued = db.execute(
                    "SELECT COUNT(*) FROM analysis_tasks WHERE status = 'queued'"
                ).fetchone()[0]
                if queued >= max(1, max_queued):
                    return None
            task_id = uuid4().hex
            submitted_at = _now()
            status = "cancelled" if cancelled_early else "queued"
            error_code = "cancelled_by_user" if cancelled_early else None
            error_summary = CANCELLED_SUMMARY if cancelled_early else None
            if cancelled_early:
                db.execute("DELETE FROM analysis_task_cancellations WHERE idempotency_key = ?", (idempotency_key,))
            db.execute(
                """INSERT INTO analysis_tasks(
                    task_id, idempotency_key, request_json, status, stage, model,
                    submitted_at, finished_at, error_code, error_summary, attempt_counts_json, diagnostics_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, '{}', '{}')""",
                (
                    task_id,
                    idempotency_key,
                    json.dumps(safe_request, ensure_ascii=False, separators=(",", ":")),
                    status,
                    status,
                    model,
                    submitted_at,
                    submitted_at if cancelled_early else None,
                    error_code,
                    error_summary,
                ),
            )
            row = db.execute("SELECT * FROM analysis_tasks WHERE task_id = ?", (task_id,)).fetchone()
            return _task_from_row(row), True

    def claim_next(self) -> AnalysisTask | None:
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT task_id FROM analysis_tasks WHERE status = 'queued' ORDER BY submitted_at, rowid LIMIT 1"
            ).fetchone()
            if row is None:
                return None
            now = _now()
            changed = db.execute(
                "UPDATE analysis_tasks SET status = 'running', stage = 'preflight', started_at = ? "
                "WHERE task_id = ? AND status = 'queued'",
                (now, row["task_id"]),
            ).rowcount
            if changed != 1:
                return None
            claimed = db.execute(
                "SELECT * FROM analysis_tasks WHERE task_id = ?", (row["task_id"],)
            ).fetchone()
            return _task_from_row(claimed)

    def get(self, task_id: str) -> AnalysisTask:
        with self._connect() as db:
            row = db.execute("SELECT * FROM analysis_tasks WHERE task_id = ?", (task_id,)).fetchone()
        if row is None:
            raise KeyError(task_id)
        return _task_from_row(row)

    def get_by_idempotency_key(self, idempotency_key: str) -> AnalysisTask | None:
        with self._connect() as db:
            row = db.execute(
                "SELECT * FROM analysis_tasks WHERE idempotency_key = ?", (idempotency_key,)
            ).fetchone()
        return _task_from_row(row) if row is not None else None

    def set_stage(self, task_id: str, stage: str, diagnostics: dict[str, object] | None = None) -> None:
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT diagnostics_json FROM analysis_tasks WHERE task_id = ? AND status = 'running'",
                (task_id,),
            ).fetchone()
            if row is None:
                raise ValueError("analysis task is not running")
            merged_diagnostics = _json_object(row["diagnostics_json"])
            if diagnostics:
                merged_diagnostics.update(diagnostics)
            changed = db.execute(
                "UPDATE analysis_tasks SET stage = ?, diagnostics_json = ? WHERE task_id = ? AND status = 'running'",
                (
                    stage,
                    json.dumps(merged_diagnostics, ensure_ascii=False, separators=(",", ":")),
                    task_id,
                ),
            ).rowcount
        if changed != 1:
            raise ValueError("analysis task is not running")

    def succeed(self, task_id: str, analysis_id: str, diagnostics: dict[str, object]) -> None:
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            changed = db.execute(
                """UPDATE analysis_tasks SET status = 'succeeded', stage = 'succeeded',
                    finished_at = ?, analysis_id = ?, diagnostics_json = ?,
                    error_code = NULL, error_summary = NULL
                   WHERE task_id = ? AND status = 'running'""",
                (_now(), analysis_id, json.dumps(diagnostics, ensure_ascii=False, separators=(",", ":")), task_id),
            ).rowcount
        if changed != 1:
            raise ValueError("analysis task is not running")

    def fail(
        self,
        task_id: str,
        error_code: str,
        error_summary: str,
        attempt_counts: dict[str, int] | None = None,
        diagnostics: dict[str, object] | None = None,
    ) -> None:
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            changed = db.execute(
                """UPDATE analysis_tasks SET status = 'failed', stage = 'failed',
                    finished_at = ?, error_code = ?, error_summary = ?,
                    attempt_counts_json = ?, diagnostics_json = ?
                   WHERE task_id = ? AND status IN ('queued', 'running')""",
                (
                    _now(),
                    error_code,
                    error_summary,
                    json.dumps(attempt_counts or {}, ensure_ascii=False, separators=(",", ":")),
                    json.dumps(diagnostics or {}, ensure_ascii=False, separators=(",", ":")),
                    task_id,
                ),
            ).rowcount
        if changed != 1:
            raise ValueError("analysis task is already terminal or unknown")

    def request_cancel(self, task_id: str) -> tuple[AnalysisTask, bool]:
        """Atomically cancel queued/running work and return whether this call won."""
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT * FROM analysis_tasks WHERE task_id = ?", (task_id,)).fetchone()
            if row is None:
                raise KeyError(task_id)
            changed = db.execute(
                """UPDATE analysis_tasks SET status = 'cancelled', stage = 'cancelled',
                    finished_at = ?, error_code = 'cancelled_by_user',
                    error_summary = ?
                   WHERE task_id = ? AND status IN ('queued', 'running')""",
                (_now(), CANCELLED_SUMMARY, task_id),
            ).rowcount
            current = db.execute("SELECT * FROM analysis_tasks WHERE task_id = ?", (task_id,)).fetchone()
            return _task_from_row(current), changed == 1

    def request_cancel_by_idempotency_key(self, idempotency_key: str) -> tuple[AnalysisTask | None, bool]:
        """Cancel an existing task or persist a marker that blocks a late create."""
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT * FROM analysis_tasks WHERE idempotency_key = ?", (idempotency_key,)
            ).fetchone()
            if row is None:
                expiry = (datetime.now(timezone.utc) - EARLY_CANCELLATION_TTL).isoformat()
                db.execute("DELETE FROM analysis_task_cancellations WHERE requested_at < ?", (expiry,))
                marker = db.execute(
                    "SELECT 1 FROM analysis_task_cancellations WHERE idempotency_key = ?", (idempotency_key,)
                ).fetchone()
                if marker is not None:
                    return None, False
                marker_count = db.execute("SELECT COUNT(*) FROM analysis_task_cancellations").fetchone()[0]
                if marker_count >= MAX_EARLY_CANCELLATION_MARKERS:
                    raise OverflowError("too many pending analysis cancellation markers")
                db.execute(
                    "INSERT INTO analysis_task_cancellations(idempotency_key, requested_at) VALUES (?, ?)",
                    (idempotency_key, _now()),
                )
                return None, True
            changed = db.execute(
                """UPDATE analysis_tasks SET status = 'cancelled', stage = 'cancelled',
                    finished_at = ?, error_code = 'cancelled_by_user', error_summary = ?
                    WHERE task_id = ? AND status IN ('queued', 'running')""",
                (_now(), CANCELLED_SUMMARY, row["task_id"]),
            ).rowcount
            current = db.execute(
                "SELECT * FROM analysis_tasks WHERE task_id = ?", (row["task_id"],)
            ).fetchone()
            return _task_from_row(current), changed == 1

    def recover_interrupted(self) -> int:
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            return db.execute(
                """UPDATE analysis_tasks SET status = 'failed', stage = 'failed',
                    finished_at = ?, error_code = 'worker_interrupted',
                    error_summary = '服务器重启时任务仍在运行；为避免重复计费，该任务未自动重放。',
                    diagnostics_json = '{}'
                   WHERE status = 'running'""",
                (_now(),),
            ).rowcount

    def prune_terminal(self, before: datetime) -> int:
        if before.tzinfo is None:
            before = before.replace(tzinfo=timezone.utc)
        with self._connect() as db:
            removed = db.execute(
                "DELETE FROM analysis_tasks WHERE status IN ('succeeded', 'failed', 'cancelled') AND submitted_at < ?",
                (before.astimezone(timezone.utc).isoformat(),),
            ).rowcount
            db.execute(
                "DELETE FROM analysis_task_cancellations WHERE requested_at < ?",
                (before.astimezone(timezone.utc).isoformat(),),
            )
            return removed
