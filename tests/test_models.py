import httpx
import pytest

from issuegate.models import DeepSeekModelCatalog


def test_configured_catalog_uses_the_same_saved_key_as_analysis(monkeypatch):
    from issuegate import models

    monkeypatch.setattr(models, "deepseek_api_key", lambda: "saved-test-key")
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    assert models.configured_model_catalog().api_key == "saved-test-key"


@pytest.mark.asyncio
async def test_remote_catalog_normalizes_models_and_prefers_configured_default():
    payload = {
        "data": [
            {"id": "deepseek-v4-pro", "object": "model"},
            {"id": "deepseek-flash", "object": "model"},
            {"id": "deepseek-flash", "object": "model"},
            {"id": ""},
            {"id": 42},
        ]
    }
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json=payload))
    catalog = DeepSeekModelCatalog(
        api_key="test-key",
        configured_model="deepseek-v4-pro",
        transport=transport,
    )

    result = await catalog.list_models()

    assert [item.id for item in result.models] == ["deepseek-v4-pro", "deepseek-flash"]
    assert result.default_model == "deepseek-v4-pro"
    assert result.source == "remote"
    assert result.llm_enabled is True


@pytest.mark.asyncio
async def test_remote_catalog_prefers_flash_when_configured_model_is_unavailable():
    transport = httpx.MockTransport(
        lambda request: httpx.Response(200, json={"data": [{"id": "other"}, {"id": "deepseek-flash"}]})
    )

    result = await DeepSeekModelCatalog(
        api_key="test-key",
        configured_model="retired-model",
        transport=transport,
    ).list_models()

    assert result.default_model == "deepseek-flash"


@pytest.mark.asyncio
async def test_missing_key_returns_safe_fallback_in_rule_mode():
    result = await DeepSeekModelCatalog(api_key=None).list_models()

    assert [item.id for item in result.models] == ["deepseek-flash", "deepseek-v4-pro"]
    assert result.default_model == "deepseek-flash"
    assert result.source == "fallback"
    assert result.llm_enabled is False
    assert "API Key" in result.message


@pytest.mark.asyncio
async def test_upstream_error_returns_fallback_without_exposing_response_body():
    transport = httpx.MockTransport(
        lambda request: httpx.Response(401, text="secret upstream account detail")
    )

    result = await DeepSeekModelCatalog(api_key="bad-key", transport=transport).list_models()

    assert result.source == "fallback"
    assert result.llm_enabled is True
    assert "secret upstream account detail" not in result.message
    assert "暂时无法读取" in result.message


@pytest.mark.asyncio
async def test_remote_catalog_refreshes_models_omitted_by_startup_probe():
    def remote_catalog(request):
        return httpx.Response(200, json={"data": [{"id": "deepseek-v4-pro"}, {"id": "deepseek-flash"}]})

    result = await DeepSeekModelCatalog(
        api_key="test-key",
        configured_model="deepseek-v4-pro",
        verified_model_ids=["deepseek-flash"],
        transport=httpx.MockTransport(remote_catalog),
    ).list_models()

    assert [item.id for item in result.models] == ["deepseek-v4-pro", "deepseek-flash"]
    assert result.default_model == "deepseek-v4-pro"
    assert result.source == "remote"


@pytest.mark.asyncio
async def test_startup_verified_models_are_backup_when_discovery_fails():
    result = await DeepSeekModelCatalog(
        api_key="test-key", verified_model_ids=["deepseek-flash"],
        transport=httpx.MockTransport(lambda r: httpx.Response(503)),
    ).list_models()
    assert result.source == "verified"
    assert [item.id for item in result.models] == ["deepseek-flash"]
