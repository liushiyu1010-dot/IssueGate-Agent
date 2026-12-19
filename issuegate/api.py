from __future__ import annotations

from collections import deque
import asyncio
import logging
import os
from pathlib import Path
import threading
import time
from datetime import datetime, timezone
from typing import Any

from fastapi import FastAPI, Header, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

from issuegate.agent import AgentTimeoutError, IssueGateAgent
from issuegate.analysis_tasks import AnalysisTaskStore
from issuegate.analysis_worker import AnalysisTaskWorker, preflight_deepseek_model
from issuegate.domain import AnalysisRequest, AnalysisResult, HumanReviewDecision, ModelCatalog, ReviewDecisionRequest
from issuegate.embedding import get_embedding_provider
from issuegate.github import GitHubError, parse_issue_url
from issuegate.llm import ModelInvocationError
from issuegate.models import configured_model_catalog
from issuegate.resources import load_demo_payload
from issuegate.reviews import ReviewConflict, ReviewStore
from issuegate.secrets import deepseek_api_key
from issuegate.service import DemoTools, analyze_github_issue

logger = logging.getLogger(__name__)
WEB = Path(__file__).resolve().parent / "web"
PORTFOLIO = WEB
ENVIRONMENT = os.getenv("ISSUEGATE_ENV", "development").strip().lower() or "development"
PRODUCTION = ENVIRONMENT == "production"
MAX_REQUEST_BYTES = max(4096, int(os.getenv("ISSUEGATE_MAX_REQUEST_BYTES", "8192")))
RATE_LIMIT_PER_IP = max(1, int(os.getenv("ISSUEGATE_RATE_LIMIT_PER_IP", "3")))
CANCEL_RATE_LIMIT_PER_IP = max(1, int(os.getenv("ISSUEGATE_CANCEL_RATE_LIMIT_PER_IP", "30")))
RATE_LIMIT_WINDOW_SECONDS = max(1, float(os.getenv("ISSUEGATE_RATE_LIMIT_WINDOW_SECONDS", "60")))
MAX_CONCURRENT_ANALYSES = max(1, int(os.getenv("ISSUEGATE_MAX_CONCURRENT_ANALYSES", "2")))
MAX_QUEUED_ANALYSES = max(1, int(os.getenv("ISSUEGATE_MAX_QUEUED_ANALYSES", "20")))
CACHE_TTL_SECONDS = max(1, float(os.getenv("ISSUEGATE_ANALYSIS_CACHE_TTL_SECONDS", "120")))


class _IpRateLimiter:
    def __init__(self, limit: int, window_seconds: float) -> None:
        self.limit = limit
        self.window_seconds = window_seconds
        self._entries: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def allow(self, client_ip: str) -> bool:
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            timestamps = self._entries.setdefault(client_ip, deque())
            while timestamps and timestamps[0] <= cutoff:
                timestamps.popleft()
            if len(timestamps) >= self.limit:
                return False
            timestamps.append(now)
            if len(self._entries) > 1024:
                self._entries = {key: value for key, value in self._entries.items() if value and value[-1] > cutoff}
            return True


_rate_limiter = _IpRateLimiter(RATE_LIMIT_PER_IP, RATE_LIMIT_WINDOW_SECONDS)
_cancel_rate_limiter = _IpRateLimiter(CANCEL_RATE_LIMIT_PER_IP, RATE_LIMIT_WINDOW_SECONDS)
_analysis_slots = threading.BoundedSemaphore(MAX_CONCURRENT_ANALYSES)
_result_cache: dict[str, tuple[float, AnalysisResult]] = {}
_cache_lock = threading.Lock()
_warmup_task: asyncio.Task[None] | None = None
_analysis_worker: AnalysisTaskWorker | None = None


def review_store() -> ReviewStore:
    return ReviewStore()


def analysis_task_store() -> AnalysisTaskStore:
    return AnalysisTaskStore()


def _client_ip(request: Request) -> str:
    client = request.client
    return client.host if client and client.host else "unknown"


def _cache_key(issue_url: str, model: str | None) -> str:
    return f"{issue_url.strip()}\x00{model or ''}"


def _cached_result(key: str) -> AnalysisResult | None:
    now = time.monotonic()
    with _cache_lock:
        item = _result_cache.get(key)
        if item is None:
            return None
        created, result = item
        if now - created > CACHE_TTL_SECONDS:
            _result_cache.pop(key, None)
            return None
        return result.model_copy(deep=True)


def _remember_result(key: str, result: AnalysisResult) -> None:
    with _cache_lock:
        _result_cache[key] = (time.monotonic(), result.model_copy(deep=True))
        if len(_result_cache) > 512:
            oldest = min(_result_cache, key=lambda item: _result_cache[item][0])
            _result_cache.pop(oldest, None)


def _acquire_analysis_slot(request: Request) -> None:
    # Desktop launches are single-user and must preserve the existing local
    # behavior. Public throttling is enabled only for the production service.
    if not PRODUCTION:
        return
    if not _rate_limiter.allow(_client_ip(request)):
        raise HTTPException(status_code=429, detail="请求过于频繁，请稍后再试")
    if not _analysis_slots.acquire(blocking=False):
        raise HTTPException(status_code=429, detail="当前分析任务较多，请稍后再试")


def _release_analysis_slot() -> None:
    if PRODUCTION:
        _analysis_slots.release()


async def _startup() -> None:
    global _warmup_task, _analysis_worker
    provider = get_embedding_provider()
    if provider is not None and hasattr(provider, "start_background_warmup"):
        _warmup_task = provider.start_background_warmup()
    _analysis_worker = AnalysisTaskWorker(
        analysis_task_store(),
        analyze=analyze_github_issue,
        save_analysis=review_store().save_analysis,
        concurrency=MAX_CONCURRENT_ANALYSES,
        deepseek_preflight=preflight_deepseek_model,
    )
    await _analysis_worker.start()


async def _shutdown() -> None:
    global _warmup_task, _analysis_worker
    if _analysis_worker is not None:
        await _analysis_worker.shutdown()
        _analysis_worker = None
    if _warmup_task is not None and not _warmup_task.done():
        _warmup_task.cancel()
        await asyncio.gather(_warmup_task, return_exceptions=True)
    _warmup_task = None


def _cors_origins() -> list[str]:
    configured = os.getenv("ISSUEGATE_CORS_ORIGINS", "")
    if configured.strip():
        return [origin.strip() for origin in configured.split(",") if origin.strip()]
    if PRODUCTION:
        return []
    return ["http://localhost:4173", "http://127.0.0.1:4173", "http://localhost:4174", "http://127.0.0.1:4174"]


app = FastAPI(
    title="IssueGate",
    version="0.1.0",
    description="GitHub Issue 智能分诊与开发准入助手",
    docs_url=None if PRODUCTION else "/docs",
    redoc_url=None if PRODUCTION else "/redoc",
    openapi_url=None if PRODUCTION else "/openapi.json",
    on_startup=[_startup],
    on_shutdown=[_shutdown],
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins(),
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Idempotency-Key"],
)


@app.middleware("http")
async def public_request_guard(request: Request, call_next):
    if PRODUCTION and request.url.path in {"/docs", "/redoc", "/openapi.json"}:
        return JSONResponse(status_code=404, content={"error": "资源不存在"})
    if PRODUCTION and request.method in {"POST", "PUT", "PATCH"}:
        content_length = request.headers.get("content-length")
        if content_length:
            try:
                too_large = int(content_length) > MAX_REQUEST_BYTES
            except ValueError:
                too_large = True
            if too_large:
                return JSONResponse(status_code=413, content={"error": "请求内容过大"})
    return await call_next(request)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    del request, exc
    if PRODUCTION:
        return JSONResponse(status_code=422, content={"error": "请求参数无效"})
    return JSONResponse(status_code=422, content={"detail": "请求参数无效"})


@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(request: Request, exc: StarletteHTTPException):
    del request
    if not PRODUCTION:
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})
    if exc.status_code == 413:
        message = "请求内容过大"
    elif exc.status_code == 429:
        message = str(exc.detail) if isinstance(exc.detail, str) else "请求过于频繁，请稍后再试"
    elif exc.status_code in {400, 404, 409, 422}:
        message = str(exc.detail) if isinstance(exc.detail, str) else "请求无效"
    elif exc.status_code == 410:
        message = str(exc.detail) if isinstance(exc.detail, str) else "接口已迁移，请刷新页面后重试"
    elif exc.status_code in {502, 503, 504}:
        message = "分析失败，请稍后重试"
    else:
        message = "请求失败，请稍后重试"
    return JSONResponse(status_code=exc.status_code, content={"error": message})


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    logger.exception("Unhandled request %s %s", request.method, request.url.path, exc_info=exc)
    if PRODUCTION:
        return JSONResponse(status_code=500, content={"error": "分析失败，请稍后重试"})
    return JSONResponse(status_code=500, content={"detail": "服务器内部错误"})


@app.get("/api/health")
async def health() -> dict[str, Any]:
    provider = get_embedding_provider()
    embedding_state = getattr(provider, "status", "disabled") if provider is not None else "disabled"
    mode = os.getenv("ISSUEGATE_EMBEDDING", "local").strip().lower() or "local"
    return {"status": "ok", "service": "IssueGate", "environment": ENVIRONMENT, "llm_enabled": bool(deepseek_api_key()), "embedding_mode": mode, "embedding_status": embedding_state}


@app.get("/api/embedding-status")
async def embedding_status() -> dict[str, str | bool]:
    provider = get_embedding_provider()
    if provider is None:
        return {"status": "disabled", "ready": False, "provider": "none"}
    return {"status": getattr(provider, "status", "ready"), "ready": bool(getattr(provider, "is_ready", True)), "provider": getattr(provider, "name", "unknown")}


@app.get("/api/launcher-info")
async def launcher_info() -> dict[str, str]:
    key_policy = "launcher_explicit_only" if os.getenv("ISSUEGATE_DISABLE_DEEPSEEK_SECRET_FILE") == "1" else "external"
    return {"service": "IssueGate", "interface": "portfolio", "version": "1", "key_policy": key_policy}


@app.get("/api/models", response_model=ModelCatalog)
async def models() -> ModelCatalog:
    return await configured_model_catalog().list_models()


@app.post("/api/demo", response_model=AnalysisResult)
async def demo(request: Request) -> AnalysisResult:
    key = "__demo__"
    cached = _cached_result(key)
    if cached is not None:
        return cached
    _acquire_analysis_slot(request)
    try:
        payload = load_demo_payload()
        tools = DemoTools(payload)
        result = review_store().save_analysis(await IssueGateAgent(tools).analyze(payload["issue"]["url"]))
        _remember_result(key, result)
        return result
    finally:
        _release_analysis_slot()


@app.post("/api/analyze", response_model=AnalysisResult)
async def analyze(request: Request, body: AnalysisRequest, response: Response) -> AnalysisResult:
    if PRODUCTION:
        raise HTTPException(status_code=410, detail="在线分析已迁移到后台任务接口，请刷新页面后重试")
    try:
        parse_issue_url(body.issue_url)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    _acquire_analysis_slot(request)
    try:
        catalog = await configured_model_catalog().list_models()
        if not catalog.llm_enabled:
            raise HTTPException(status_code=503, detail="DeepSeek API Key 未配置，在线分析无法调用模型")
        allowed_models = {item.id for item in catalog.models}
        if body.model is not None and body.model not in allowed_models:
            raise HTTPException(status_code=422, detail="所选模型不在服务端当前可用模型列表中")
        selected_model = body.model or catalog.default_model
        try:
            token = None if PRODUCTION else body.github_token
            result = await analyze_github_issue(body.issue_url, token, model=selected_model, allowed_models=allowed_models)
            saved = review_store().save_analysis(result)
            response.headers["X-IssueGate-Result-Cache"] = "miss"
            return saved
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except AgentTimeoutError as exc:
            raise HTTPException(status_code=504, detail=str(exc)) from exc
        except ModelInvocationError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        except GitHubError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
    finally:
        _release_analysis_slot()


def _task_payload(task) -> dict[str, Any]:
    diagnostics = dict(task.diagnostics)
    now = datetime.now(timezone.utc)

    def elapsed_ms(start: str | None, end: str | None = None) -> int | None:
        if not start:
            return None
        try:
            started_at = datetime.fromisoformat(start)
            if started_at.tzinfo is None:
                started_at = started_at.replace(tzinfo=timezone.utc)
            finished_at = datetime.fromisoformat(end) if end else now
            if finished_at.tzinfo is None:
                finished_at = finished_at.replace(tzinfo=timezone.utc)
            return max(0, int((finished_at - started_at).total_seconds() * 1000))
        except (TypeError, ValueError):
            return None

    if "queue_wait_ms" not in diagnostics:
        queue_wait = elapsed_ms(task.submitted_at, task.started_at)
        if queue_wait is None and task.status == "queued":
            queue_wait = elapsed_ms(task.submitted_at)
        if queue_wait is not None:
            diagnostics["queue_wait_ms"] = queue_wait

    if task.status == "running":
        active_elapsed = elapsed_ms(diagnostics.get("active_stage_started_at"))
        if active_elapsed is not None:
            diagnostics["active_stage_elapsed_ms"] = active_elapsed
        worker_elapsed = elapsed_ms(task.started_at)
        if worker_elapsed is not None:
            diagnostics["worker_elapsed_ms"] = worker_elapsed

    return {
        "task_id": task.task_id,
        "status": task.status,
        "stage": task.stage,
        "model": task.model,
        "submitted_at": task.submitted_at,
        "started_at": task.started_at,
        "finished_at": task.finished_at,
        "error_code": task.error_code,
        "error_summary": task.error_summary,
        "attempt_counts": task.attempt_counts,
        "diagnostics": diagnostics,
    }


async def _cancel_task_by_id(task_id: str):
    if _analysis_worker is not None:
        return await _analysis_worker.cancel_task(task_id)
    task, _changed = analysis_task_store().request_cancel(task_id)
    return task


async def _cancel_task_by_idempotency_key(idempotency_key: str):
    if _analysis_worker is not None:
        return await _analysis_worker.cancel_task_by_idempotency_key(idempotency_key)
    return analysis_task_store().request_cancel_by_idempotency_key(idempotency_key)


@app.post("/api/analysis-tasks", status_code=202)
async def create_analysis_task(
    request: Request,
    body: AnalysisRequest,
    idempotency_key: str = Header(alias="Idempotency-Key", min_length=8, max_length=200),
) -> dict[str, Any]:
    try:
        parse_issue_url(body.issue_url)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    existing = analysis_task_store().get_by_idempotency_key(idempotency_key)
    if existing is not None:
        if existing.request.get("issue_url") != body.issue_url or (body.model is not None and existing.model != body.model):
            raise HTTPException(status_code=409, detail="Idempotency-Key 已用于其他分析请求")
        payload = _task_payload(existing)
        payload["poll_after_ms"] = 1000
        return payload
    if PRODUCTION and not _rate_limiter.allow(_client_ip(request)):
        raise HTTPException(status_code=429, detail="请求过于频繁，请稍后再试")
    catalog = await configured_model_catalog().list_models()
    if not catalog.llm_enabled:
        raise HTTPException(status_code=503, detail="DeepSeek API Key 未配置，在线分析无法调用模型")
    if catalog.source != "remote":
        raise HTTPException(status_code=503, detail="暂时无法验证当前 DeepSeek 账号可用模型，请稍后重试")
    allowed_models = {item.id for item in catalog.models}
    if body.model is not None and body.model not in allowed_models:
        raise HTTPException(status_code=422, detail="所选模型不在服务端当前可用模型列表中")
    selected_model = body.model or catalog.default_model
    if not selected_model:
        raise HTTPException(status_code=503, detail="服务端没有可用的 DeepSeek 模型")
    created = analysis_task_store().create(
        idempotency_key,
        {"issue_url": body.issue_url, "model": selected_model, "github_token": body.github_token},
        max_queued=MAX_QUEUED_ANALYSES,
    )
    if created is None:
        raise HTTPException(status_code=429, detail="分析任务队列已满，请稍后再试")
    task, _is_new = created
    if task.request.get("issue_url") != body.issue_url or (body.model is not None and task.model != body.model):
        raise HTTPException(status_code=409, detail="Idempotency-Key 已用于其他分析请求")
    if _analysis_worker is not None:
        _analysis_worker.wake()
    payload = _task_payload(task)
    payload["poll_after_ms"] = 1000
    return payload


@app.post("/api/analysis-tasks/cancel")
async def cancel_analysis_task(
    request: Request,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key", min_length=8, max_length=200),
) -> dict[str, Any]:
    if idempotency_key is None:
        query_key = request.query_params.get("idempotency_key")
        if query_key is not None:
            if not 8 <= len(query_key) <= 200:
                raise HTTPException(status_code=422, detail="idempotency_key 长度必须为 8 到 200 个字符")
            idempotency_key = query_key
    if idempotency_key is None:
        try:
            body = await request.json()
        except Exception:  # noqa: BLE001
            body = {}
        candidate = body.get("idempotency_key") if isinstance(body, dict) else None
        if isinstance(candidate, str) and 8 <= len(candidate) <= 200:
            idempotency_key = candidate
    if idempotency_key is None:
        raise HTTPException(status_code=422, detail="缺少有效的取消任务标识")
    if PRODUCTION and not _cancel_rate_limiter.allow(_client_ip(request)):
        raise HTTPException(status_code=429, detail="取消请求过于频繁，请稍后再试")
    try:
        task, _changed = await _cancel_task_by_idempotency_key(idempotency_key)
    except OverflowError as exc:
        raise HTTPException(status_code=429, detail="待取消任务过多，请稍后重试") from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="分析任务不存在或已经过期") from exc
    if task is None:
        return JSONResponse(
            status_code=202,
            content={
                "task_id": None,
                "status": "cancelled",
                "stage": "cancelled",
                "cancellation_pending": True,
                "poll_after_ms": 1000,
            },
        )
    payload = _task_payload(task)
    payload["poll_after_ms"] = 1000
    return payload


@app.post("/api/analysis-tasks/{task_id}/cancel")
async def cancel_analysis_task_by_id(task_id: str) -> dict[str, Any]:
    try:
        task = await _cancel_task_by_id(task_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="分析任务不存在或已经过期") from exc
    payload = _task_payload(task)
    payload["poll_after_ms"] = 1000
    return payload


@app.get("/api/analysis-tasks/{task_id}")
async def get_analysis_task(task_id: str) -> dict[str, Any]:
    try:
        task = analysis_task_store().get(task_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="分析任务不存在或已过期") from exc
    payload = _task_payload(task)
    if task.status == "succeeded" and task.analysis_id:
        try:
            payload["result"] = review_store().read_analysis(task.analysis_id).model_dump(mode="json")
        except KeyError as exc:
            raise HTTPException(status_code=500, detail="分析结果快照暂不可用") from exc
    return payload


@app.get("/api/analyses/{analysis_id}", response_model=AnalysisResult, include_in_schema=not PRODUCTION)
async def saved_analysis(analysis_id: str) -> AnalysisResult:
    if PRODUCTION:
        raise HTTPException(status_code=404, detail="资源不存在")
    try:
        return review_store().read_analysis(analysis_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="分析记录不存在") from exc


@app.get("/api/reviews/{review_id}", response_model=HumanReviewDecision, include_in_schema=not PRODUCTION)
async def get_review(review_id: str) -> HumanReviewDecision:
    if PRODUCTION:
        raise HTTPException(status_code=404, detail="资源不存在")
    try:
        return review_store().read_review(review_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="审核记录不存在") from exc


@app.post("/api/reviews/{review_id}/decision", response_model=AnalysisResult, include_in_schema=not PRODUCTION)
async def review_decision(review_id: str, body: ReviewDecisionRequest) -> AnalysisResult:
    if PRODUCTION:
        raise HTTPException(status_code=404, detail="资源不存在")
    try:
        return review_store().decide(review_id, **body.model_dump())
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="审核记录不存在") from exc
    except ReviewConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


app.mount("/static", StaticFiles(directory=WEB), name="static")
app.mount("/", StaticFiles(directory=PORTFOLIO, html=True), name="portfolio")
