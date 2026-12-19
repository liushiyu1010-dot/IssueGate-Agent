from __future__ import annotations

import json
import re
import time

import httpx
from pydantic import ValidationError

from issuegate.domain import AnalysisMode, AnalysisResult


SYSTEM_PROMPT = """你是开源项目的Issue分诊助手。根据当前Issue、检索证据和规则分析结果，改写清晰、克制、可审核的中文结论与回复。
只输出JSON对象，字段为 conclusion、next_action、reply_draft。
分类、路由、引用和任务包均由后端确定。不得宣称已经修改代码。证据不足时明确要求补充信息。"""


class ModelInvocationError(RuntimeError):
    """The selected model did not produce a valid analysis response."""


class LLMEnhancer:
    def __init__(self, api_key: str, model: str = "gpt-4.1-mini", base_url: str = "https://api.openai.com/v1", transport: httpx.AsyncBaseTransport | None = None):
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.transport = transport

    async def enhance(self, base: AnalysisResult) -> AnalysisResult:
        started_at = time.perf_counter()
        last_error: Exception | None = None
        async with httpx.AsyncClient(base_url=self.base_url, transport=self.transport, timeout=30, headers={"Authorization": f"Bearer {self.api_key}"}) as client:
            for attempt in range(2):
                try:
                    response = await self._post_once(client, base)
                    result = self._apply_response(base, response)
                    result.analysis_mode = AnalysisMode.MODEL
                    result.model_used = self.model
                    result.model_latency_ms = max(0, int((time.perf_counter() - started_at) * 1000))
                    return AnalysisResult.model_validate(result.model_dump())
                except (httpx.HTTPError, KeyError, TypeError, ValueError, AttributeError, IndexError, json.JSONDecodeError, ValidationError) as exc:
                    last_error = exc
                    if not self._should_retry(exc, attempt):
                        break
        raise ModelInvocationError(f"所选模型 {self.model} 调用失败：{self._safe_reason(last_error)}") from last_error

    async def _post_once(self, client: httpx.AsyncClient, base: AnalysisResult) -> httpx.Response:
        request_body = {
            "model": self.model,
            "temperature": 0.1,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": base.model_dump_json(exclude={"coding_packet"})},
            ],
        }
        response = await client.post("/chat/completions", json=request_body)
        response.raise_for_status()
        return response

    @staticmethod
    def _apply_response(base: AnalysisResult, response: httpx.Response) -> AnalysisResult:
        payload = response.json()
        choices = payload.get("choices") if isinstance(payload, dict) else None
        if not isinstance(choices, list) or not choices:
            raise ValueError("模型响应缺少 choices")
        content = choices[0].get("message", {}).get("content") if isinstance(choices[0], dict) else None
        if not isinstance(content, str):
            raise ValueError("模型响应 content 不是字符串")
        content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content.strip())
        data = json.loads(content)
        result = base.model_copy(deep=True)
        for field in ("conclusion", "next_action", "reply_draft"):
            if isinstance(data.get(field), str) and data[field].strip():
                setattr(result, field, data[field].strip())
        return result

    @staticmethod
    def _should_retry(exc: Exception, attempt: int) -> bool:
        if attempt > 0:
            return False
        if isinstance(exc, httpx.HTTPStatusError):
            status = exc.response.status_code
            return status == 429 or status >= 500
        return isinstance(exc, (httpx.RequestError, ValueError, TypeError, KeyError, AttributeError, IndexError, json.JSONDecodeError, ValidationError))

    @staticmethod
    def _safe_reason(exc: Exception | None) -> str:
        if isinstance(exc, httpx.HTTPStatusError):
            return f"HTTP {exc.response.status_code}"
        if isinstance(exc, httpx.RequestError):
            return "网络请求失败"
        return "模型响应无效"
