from __future__ import annotations

import asyncio
import os
import re
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

import httpx

from issuegate.domain import ModelCatalog, ModelOption
from issuegate.secrets import deepseek_api_key


FALLBACK_MODEL_IDS = ("deepseek-flash", "deepseek-v4-pro")
MODEL_ID_PATTERN = re.compile(r"^[A-Za-z0-9._:-]+$")
MODEL_CATALOG_MAX_ATTEMPTS = 3
MODEL_CATALOG_TOTAL_TIMEOUT_SECONDS = 16.0

MODEL_METADATA = {
    "deepseek-flash": (
        "DeepSeek Flash",
        "速度快、成本低，适合日常 Issue 分诊",
    ),
    "deepseek-v4-pro": (
        "DeepSeek V4 Pro",
        "适合复杂问题分析；实际路由以 DeepSeek 官方服务为准",
    ),
}


def configured_model_catalog() -> "DeepSeekModelCatalog":
    verified = os.getenv("ISSUEGATE_AVAILABLE_MODELS", "")
    return DeepSeekModelCatalog(
        api_key=deepseek_api_key(),
        configured_model=os.getenv("DEEPSEEK_MODEL") or os.getenv("OPENAI_MODEL", "deepseek-flash"),
        base_url=os.getenv("DEEPSEEK_BASE_URL") or os.getenv("OPENAI_BASE_URL", "https://api.deepseek.com"),
        verified_model_ids=verified.split(",") if verified else None,
    )


class DeepSeekModelCatalog:
    def __init__(
        self,
        api_key: str | None,
        configured_model: str | None = None,
        base_url: str = "https://api.deepseek.com",
        verified_model_ids: list[str] | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        self.api_key = api_key.strip() if api_key else None
        self.configured_model = configured_model.strip() if configured_model else None
        self.base_url = base_url.rstrip("/")
        self.verified_model_ids = self._normalize_model_ids(verified_model_ids or [])
        self.transport = transport

    async def list_models(self) -> ModelCatalog:
        if not self.api_key:
            return self.fallback(
                llm_enabled=False,
                message="未配置 DeepSeek API Key，当前分析使用规则模式。",
            )

        try:
            catalog = await asyncio.wait_for(
                self._fetch_remote_catalog(),
                timeout=MODEL_CATALOG_TOTAL_TIMEOUT_SECONDS,
            )
        except asyncio.TimeoutError:
            catalog = None
        if catalog is not None:
            return catalog

        if self.verified_model_ids:
            return self._build_catalog(
                self.verified_model_ids, source="verified", llm_enabled=True,
                message="暂时无法读取账号模型列表，显示启动时验证成功的模型；刷新页面可重新获取。",
            )
        return self.fallback(
            llm_enabled=True,
            message="暂时无法读取账号模型列表，已显示官方主模型回退选项。",
        )

    async def _fetch_remote_catalog(self) -> ModelCatalog | None:
        deadline = time.monotonic() + MODEL_CATALOG_TOTAL_TIMEOUT_SECONDS
        for attempt in range(MODEL_CATALOG_MAX_ATTEMPTS):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            try:
                async with httpx.AsyncClient(
                    transport=self.transport,
                    timeout=min(5.0, remaining),
                    headers={"Authorization": f"Bearer {self.api_key}"},
                ) as client:
                    response = await client.get(f"{self.base_url}/models")
                    response.raise_for_status()
                    payload = response.json()
                model_ids = self._parse_model_ids(payload)
                if not model_ids:
                    raise ValueError("empty model catalog")
                return self._build_catalog(
                    model_ids,
                    source="remote",
                    llm_enabled=True,
                    message="已读取当前 DeepSeek API 账号可用模型。",
                )
            except (httpx.HTTPError, ValueError, TypeError) as exc:
                if attempt + 1 >= MODEL_CATALOG_MAX_ATTEMPTS or not self._catalog_error_is_retryable(exc):
                    return None
                delay = self._catalog_retry_delay(attempt, exc)
                remaining = deadline - time.monotonic()
                if delay is None or delay >= remaining:
                    return None
                await asyncio.sleep(delay)
        return None

    @staticmethod
    def _catalog_error_is_retryable(exc: Exception) -> bool:
        if isinstance(exc, httpx.HTTPStatusError):
            status_code = exc.response.status_code
            return status_code in {408, 425, 429} or status_code >= 500
        return isinstance(exc, (httpx.TransportError, ValueError, TypeError))

    @staticmethod
    def _catalog_retry_delay(attempt: int, exc: Exception) -> float | None:
        if isinstance(exc, httpx.HTTPStatusError):
            retry_after = exc.response.headers.get("Retry-After", "").strip()
            if retry_after:
                try:
                    return max(0.0, float(retry_after))
                except ValueError:
                    try:
                        retry_at = parsedate_to_datetime(retry_after)
                        if retry_at.tzinfo is None:
                            retry_at = retry_at.replace(tzinfo=timezone.utc)
                        return max(0.0, retry_at.timestamp() - datetime.now(timezone.utc).timestamp())
                    except (TypeError, ValueError, OverflowError):
                        pass
        return min(1.0, 0.2 * (2**attempt))

    def fallback(self, llm_enabled: bool, message: str) -> ModelCatalog:
        return self._build_catalog(
            list(FALLBACK_MODEL_IDS),
            source="fallback",
            llm_enabled=llm_enabled,
            message=message,
        )

    def _build_catalog(
        self,
        model_ids: list[str],
        *,
        source: str,
        llm_enabled: bool,
        message: str,
    ) -> ModelCatalog:
        default_model = self._select_default(model_ids)
        return ModelCatalog(
            models=[self._to_option(model_id) for model_id in model_ids],
            default_model=default_model,
            source=source,
            llm_enabled=llm_enabled,
            message=message,
        )

    def _select_default(self, model_ids: list[str]) -> str | None:
        if self.configured_model in model_ids:
            return self.configured_model
        if "deepseek-flash" in model_ids:
            return "deepseek-flash"
        return model_ids[0] if model_ids else None

    @staticmethod
    def _parse_model_ids(payload: object) -> list[str]:
        if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
            raise ValueError("invalid model catalog")
        values = [item.get("id") for item in payload["data"] if isinstance(item, dict)]
        return DeepSeekModelCatalog._normalize_model_ids(values)

    @staticmethod
    def _normalize_model_ids(values: list[object]) -> list[str]:
        result: list[str] = []
        for model_id in values:
            if (
                isinstance(model_id, str)
                and (clean_id := model_id.strip())
                and MODEL_ID_PATTERN.fullmatch(clean_id)
                and clean_id not in result
            ):
                result.append(clean_id)
        return result

    @staticmethod
    def _to_option(model_id: str) -> ModelOption:
        name, description = MODEL_METADATA.get(
            model_id,
            (model_id, "当前 DeepSeek API 账号返回的可用模型"),
        )
        return ModelOption(
            id=model_id,
            name=name,
            description=description,
            recommended=model_id == "deepseek-flash",
        )
