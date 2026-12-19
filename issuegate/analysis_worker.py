from __future__ import annotations

import asyncio
import inspect
import logging
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Callable
from urllib.parse import urlsplit

from issuegate.analysis_tasks import AnalysisTask, AnalysisTaskStore
from issuegate.domain import AnalysisMode, AnalysisResult
from issuegate.github import GitHubError
from issuegate.llm import ModelInvocationError
from issuegate.models import configured_model_catalog
from issuegate.service import BgeM3UnavailableError, deepseek_settings

logger = logging.getLogger(__name__)


class DeepSeekPreflightError(ModelInvocationError):
    def __init__(self, error_code: str, safe_summary: str) -> None:
        super().__init__(safe_summary)
        self.error_code = error_code
        self.safe_summary = safe_summary


async def preflight_deepseek_model(model: str) -> set[str]:
    api_key, _, base_url = deepseek_settings()
    if not api_key or not api_key.strip():
        raise DeepSeekPreflightError(
            "deepseek_auth_failed",
            "DeepSeek API Key 未配置，任务在读取 GitHub Issue 前已停止。",
        )

    try:
        endpoint = urlsplit(base_url.strip())
        valid_endpoint = (
            endpoint.scheme.lower() == "https"
            and bool(endpoint.hostname)
            and endpoint.username is None
            and endpoint.password is None
            and not endpoint.query
            and not endpoint.fragment
        )
    except (AttributeError, TypeError, ValueError):
        valid_endpoint = False
    if not valid_endpoint:
        raise DeepSeekPreflightError(
            "deepseek_configuration_invalid",
            "DeepSeek API endpoint 配置无效或不安全，任务在读取 GitHub Issue 前已停止。",
        )

    try:
        catalog = await configured_model_catalog().list_models()
    except Exception as exc:  # noqa: BLE001
        raise DeepSeekPreflightError(
            "deepseek_configuration_invalid",
            "无法验证当前 DeepSeek API 配置，任务在读取 GitHub Issue 前已停止。",
        ) from exc

    if not catalog.llm_enabled or catalog.source != "remote":
        raise DeepSeekPreflightError(
            "deepseek_configuration_invalid",
            "无法从当前 DeepSeek API 验证账号可用模型，任务在读取 GitHub Issue 前已停止。",
        )
    allowed_models = {item.id for item in catalog.models}
    if model not in allowed_models:
        raise DeepSeekPreflightError(
            "deepseek_model_unavailable",
            "所选模型不在当前 DeepSeek 账号可用模型目录中，任务在读取 GitHub Issue 前已停止。",
        )
    return allowed_models

_SAFE_CALL_FIELDS = {
    "stage", "requested_model", "returned_model", "status", "attempts",
    "finish_reason", "http_status", "failure_reason", "api_error_type",
    "api_error_code", "elapsed_ms", "deadline_seconds", "prompt_tokens",
    "completion_tokens", "reasoning_tokens", "prompt_cache_hit_tokens",
    "prompt_cache_miss_tokens", "output_chars", "parse_status", "schema_error",
    "parse_error", "json_generation", "thinking", "reasoning_effort", "max_tokens",
}


def _safe_model_calls(records: list[dict[str, object]]) -> list[dict[str, object]]:
    return [{key: value for key, value in record.items() if key in _SAFE_CALL_FIELDS} for record in records]


def _attempt_counts(records: list[dict[str, object]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for record in records:
        stage = record.get("stage")
        attempts = record.get("attempts")
        if stage in {"retrieval", "synthesis"} and isinstance(attempts, int):
            counts[stage] = max(counts.get(stage, 0), attempts)
    return counts


def _has_successful_stage(records: list[dict[str, object]], stage: str, model: str) -> bool:
    return any(
        record.get("stage") == stage
        and record.get("requested_model") == model
        and record.get("returned_model") == model
        and record.get("status") == "succeeded"
        and record.get("parse_status") == "ok"
        for record in records
    )


def _proof_failure(result: AnalysisResult, selected_model: str) -> str | None:
    records = result.model_calls
    if result.analysis_mode is not AnalysisMode.DEEPSEEK or result.model_used != selected_model:
        return "模型身份与在线分析模式不匹配"
    if not _has_successful_stage(records, "retrieval", selected_model):
        return "DeepSeek 检索规划阶段未完成或未通过校验"
    if not _has_successful_stage(records, "synthesis", selected_model):
        return "DeepSeek 分析合成阶段未完成或未通过校验"
    if result.embedding_provider != "bge-m3":
        return "实际语义检索提供方不是 BGE-M3"
    if result.semantic_query_count < 1:
        return "未记录到真实 BGE-M3 向量查询"
    return None


def _failure_details(exc: Exception) -> tuple[str, str]:
    if isinstance(exc, DeepSeekPreflightError):
        return exc.error_code, exc.safe_summary
    if isinstance(exc, BgeM3UnavailableError):
        return "bge_m3_unavailable", "BGE-M3 未就绪，未开始在线分析。"
    if isinstance(exc, GitHubError):
        return "github_failure", "GitHub 无法提供此 Issue 的必要信息。"
    if isinstance(exc, ModelInvocationError):
        message = str(exc).lower()
        if "401" in message or "unauthorized" in message or "鉴权" in message or "api key" in message:
            return "deepseek_auth_failed", "DeepSeek API 鉴权失败，请检查服务端 API 配置。"
        if "429" in message or "rate limit" in message or "限流" in message:
            return "deepseek_rate_limited", "DeepSeek 当前限流，已完成本阶段允许的重试。"
        if "截断" in message or "truncated" in message:
            return "deepseek_output_truncated", "DeepSeek 输出被截断，自动精简重试后仍未通过。"
        if "schema" in message.lower() or "结构" in message:
            return "deepseek_schema_invalid", "DeepSeek 输出未通过结构校验，自动修正后仍未通过。"
        if "timeout" in message.lower() or "超时" in message or "deadline" in message.lower():
            return "deepseek_timeout", "DeepSeek 调用超时，已完成本阶段允许的重试。"
        return "analysis_failed", "DeepSeek 分析调用失败，未返回规则结果。"
    return "analysis_failed", "在线分析失败，未保存为成功结果。"


class AnalysisTaskWorker:
    def __init__(
        self,
        store: AnalysisTaskStore,
        *,
        analyze: Callable[..., Any],
        save_analysis: Callable[[AnalysisResult], Any],
        concurrency: int = 1,
        poll_seconds: float = 0.5,
        prune_interval_seconds: float = 3600.0,
        deepseek_preflight: Callable[[str], Any] = preflight_deepseek_model,
    ) -> None:
        self.store = store
        self.analyze = analyze
        self.save_analysis = save_analysis
        self.concurrency = max(1, concurrency)
        self.poll_seconds = max(0.05, poll_seconds)
        self.prune_interval_seconds = max(0.01, prune_interval_seconds)
        self.deepseek_preflight = deepseek_preflight
        self._wake_event = asyncio.Event()
        self._stop_event = asyncio.Event()
        self._workers: list[asyncio.Task[None]] = []
        self._active_jobs: dict[str, asyncio.Task[None]] = {}
        self._prune_worker: asyncio.Task[None] | None = None

    def wake(self) -> None:
        self._wake_event.set()

    async def cancel_task(self, task_id: str) -> AnalysisTask:
        task, changed = self.store.request_cancel(task_id)
        if changed:
            self._interrupt_active_task(task_id)
        return task

    async def cancel_task_by_idempotency_key(self, idempotency_key: str) -> tuple[AnalysisTask | None, bool]:
        task, changed = self.store.request_cancel_by_idempotency_key(idempotency_key)
        if task is not None and changed:
            self._interrupt_active_task(task.task_id)
        return task, changed

    def _interrupt_active_task(self, task_id: str) -> None:
        active = self._active_jobs.get(task_id)
        if active is not None and not active.done():
            active.cancel()
        logger.info("analysis task cancelled task_id=%s", task_id)

    async def startup_recovery(self) -> None:
        interrupted = self.store.recover_interrupted()
        self.store.prune_terminal(datetime.now(timezone.utc) - timedelta(days=30))
        if interrupted:
            logger.warning("analysis task recovery marked interrupted tasks failed count=%d", interrupted)

    async def start(self) -> None:
        if self._workers:
            return
        await self.startup_recovery()
        self._stop_event.clear()
        self._workers = [
            asyncio.create_task(self._run_loop(), name=f"issuegate-analysis-worker-{index + 1}")
            for index in range(self.concurrency)
        ]
        self._prune_worker = asyncio.create_task(
            self._prune_loop(), name="issuegate-analysis-task-retention"
        )

    async def shutdown(self) -> None:
        self._stop_event.set()
        self.wake()
        for task in self._workers:
            task.cancel()
        if self._workers:
            await asyncio.gather(*self._workers, return_exceptions=True)
        self._workers = []
        if self._prune_worker is not None:
            self._prune_worker.cancel()
            await asyncio.gather(self._prune_worker, return_exceptions=True)
            self._prune_worker = None

    async def _prune_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=self.prune_interval_seconds)
            except asyncio.TimeoutError:
                removed = self.store.prune_terminal(datetime.now(timezone.utc) - timedelta(days=30))
                if removed:
                    logger.info("expired analysis tasks pruned count=%d", removed)

    async def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            if await self.process_next():
                continue
            self._wake_event.clear()
            try:
                await asyncio.wait_for(self._wake_event.wait(), timeout=self.poll_seconds)
            except asyncio.TimeoutError:
                pass

    async def process_next(self) -> bool:
        task = self.store.claim_next()
        if task is None:
            return False
        job = asyncio.create_task(self._process(task), name=f"issuegate-analysis-job-{task.task_id}")
        self._active_jobs[task.task_id] = job
        try:
            await job
        except asyncio.CancelledError:
            current = asyncio.current_task()
            if current is not None and current.cancelling():
                raise
            # A user canceled the child job. Keep the long-lived worker loop alive.
        finally:
            if self._active_jobs.get(task.task_id) is job:
                self._active_jobs.pop(task.task_id, None)
        return True

    async def _process(self, task: AnalysisTask) -> None:
        model_calls: list[dict[str, object]] = []
        worker_started = time.perf_counter()
        stage_started = worker_started
        active_stage: str | None = None
        active_stage_started_at: datetime | None = None
        stage_durations_ms: dict[str, int] = {}

        try:
            submitted_at = datetime.fromisoformat(task.submitted_at)
            claimed_at = datetime.fromisoformat(task.started_at) if task.started_at else submitted_at
            queue_wait_ms = max(0, int((claimed_at - submitted_at).total_seconds() * 1000))
        except (TypeError, ValueError):
            queue_wait_ms = 0

        def timing_diagnostics(*, finalize: bool = False) -> dict[str, object]:
            durations = dict(stage_durations_ms)
            now = time.perf_counter()
            active_elapsed_ms = max(0, int((now - stage_started) * 1000))
            if finalize and active_stage is not None:
                durations[active_stage] = durations.get(active_stage, 0) + active_elapsed_ms
            diagnostics: dict[str, object] = {
                "queue_wait_ms": queue_wait_ms,
                "stage_durations_ms": durations,
                "worker_elapsed_ms": max(0, int((now - worker_started) * 1000)),
                "last_execution_stage": active_stage,
            }
            if active_stage is not None and not finalize and active_stage_started_at is not None:
                diagnostics["active_stage_started_at"] = active_stage_started_at.isoformat()
                diagnostics["active_stage_elapsed_ms"] = active_elapsed_ms
            return diagnostics

        def set_stage(stage: str) -> None:
            nonlocal active_stage, active_stage_started_at, stage_started
            now = time.perf_counter()
            if active_stage is not None:
                elapsed_ms = max(0, int((now - stage_started) * 1000))
                stage_durations_ms[active_stage] = stage_durations_ms.get(active_stage, 0) + elapsed_ms
            active_stage = stage
            stage_started = now
            active_stage_started_at = datetime.now(timezone.utc)
            self.store.set_stage(task.task_id, stage, timing_diagnostics())
            logger.info("analysis task stage task_id=%s stage=%s", task.task_id, stage)

        try:
            set_stage("preflight")
            allowed_models = self.deepseek_preflight(task.model)
            if inspect.isawaitable(allowed_models):
                allowed_models = await allowed_models
            if not isinstance(allowed_models, (set, frozenset)) or task.model not in allowed_models:
                raise DeepSeekPreflightError(
                    "deepseek_model_unavailable",
                    "DeepSeek 当前可用模型验证未通过，任务在读取 GitHub Issue 前已停止。",
                )
            result = await self.analyze(
                str(task.request["issue_url"]),
                None,
                model=task.model,
                allowed_models=set(allowed_models),
                stage_callback=set_stage,
            )
            model_calls = _safe_model_calls(result.model_calls)
            proof_error = _proof_failure(result, task.model)
            if proof_error is not None:
                diagnostics = timing_diagnostics(finalize=True)
                diagnostics.update({
                    "model_calls": model_calls,
                    "embedding_provider": result.embedding_provider,
                    "semantic_query_count": result.semantic_query_count,
                    "vector_hit_count": result.vector_hit_count,
                    "semantic_embedding_ms": result.semantic_embedding_ms,
                    "vector_search_ms": result.vector_search_ms,
                    "semantic_query_cache_hits": result.semantic_query_cache_hits,
                    "timing_breakdown_ms": result.timing_breakdown_ms,
                })
                self.store.fail(
                    task.task_id,
                    "analysis_proof_incomplete",
                    "在线分析缺少 DeepSeek 或 BGE-M3 成功凭证，未保存结果。",
                    _attempt_counts(result.model_calls),
                    diagnostics,
                )
                logger.warning("analysis task failed task_id=%s stage=success_gate error=analysis_proof_incomplete", task.task_id)
                return
            set_stage("saving_result")
            saved = self.save_analysis(result)
            if inspect.isawaitable(saved):
                saved = await saved
            analysis_id = getattr(saved, "analysis_id", None)
            if not isinstance(analysis_id, str) or not analysis_id:
                raise RuntimeError("saved analysis did not return an analysis id")
            diagnostics = timing_diagnostics(finalize=True)
            diagnostics.update({
                "model_calls": model_calls,
                "embedding_provider": result.embedding_provider,
                "semantic_query_count": result.semantic_query_count,
                "vector_hit_count": result.vector_hit_count,
                "retrieval_methods_used": result.retrieval_methods_used,
                "semantic_embedding_ms": result.semantic_embedding_ms,
                "vector_search_ms": result.vector_search_ms,
                "semantic_query_cache_hits": result.semantic_query_cache_hits,
                "timing_breakdown_ms": result.timing_breakdown_ms,
                "attempt_counts": _attempt_counts(result.model_calls),
            })
            self.store.succeed(
                task.task_id,
                analysis_id,
                diagnostics,
            )
            logger.info("analysis task succeeded task_id=%s stage=succeeded", task.task_id)
        except asyncio.CancelledError:
            # request_cancel() has already committed the terminal state. Do not
            # turn a user cancellation into a provider failure or save a result.
            raise
        except Exception as exc:  # noqa: BLE001
            error_code, summary = _failure_details(exc)
            model_calls = _safe_model_calls(getattr(exc, "call_records", []))
            diagnostics = timing_diagnostics(finalize=True)
            diagnostics["model_calls"] = model_calls
            self.store.fail(
                task.task_id,
                error_code,
                summary,
                _attempt_counts(model_calls),
                diagnostics,
            )
            logger.warning("analysis task failed task_id=%s stage=failed error=%s", task.task_id, error_code)
