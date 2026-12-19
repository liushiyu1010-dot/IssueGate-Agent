import httpx
import pytest

from issuegate.domain import AnalysisResult, Evidence, Issue, Route
from issuegate.llm import LLMEnhancer, ModelInvocationError


@pytest.mark.asyncio
async def test_llm_enhancer_updates_language_but_preserves_route_and_valid_citations():
    payload = {"choices": [{"message": {"content": '{"category":"bug","conclusion":"证据显示为导出缺陷。","next_action":"复核后转开发","reply_draft":"感谢反馈，请参考关联问题。","citation_ids":["issue-3","invented"]}'}}]}
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json=payload))
    issue = Issue(owner="a", repo="b", number=1, title="Export error", url="https://github.com/a/b/issues/1")
    evidence = [Evidence(id="issue-3", kind="issue", title="Export error", excerpt="same", url="https://github.com/a/b/issues/3")]
    base = AnalysisResult(issue=issue, category="bug", route=Route.DUPLICATE_REVIEW, confidence=0.8, evidence=evidence, citation_ids=["issue-3"], reply_draft="base")
    enhancer = LLMEnhancer(api_key="test", transport=transport)
    result = await enhancer.enhance(base)
    assert result.route is Route.DUPLICATE_REVIEW
    assert result.conclusion == "证据显示为导出缺陷。"
    assert result.citation_ids == ["issue-3"]
    assert result.analysis_mode == "model"
    assert result.model_used == "gpt-4.1-mini"
    assert result.model_latency_ms >= 0


@pytest.mark.asyncio
async def test_llm_enhancer_fails_closed_on_invalid_json():
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json={"choices": [{"message": {"content": "not json"}}]}))
    issue = Issue(owner="a", repo="b", number=1, title="Question", url="https://github.com/a/b/issues/1")
    base = AnalysisResult(issue=issue, category="question", route=Route.NEEDS_INFO, confidence=0.5, reply_draft="base")
    with pytest.raises(ModelInvocationError, match="模型响应无效"):
        await LLMEnhancer(api_key="test", transport=transport).enhance(base)


@pytest.mark.asyncio
async def test_llm_enhancer_cannot_change_backend_classification_or_citations():
    payload = {"choices": [{"message": {"content": '{"category":"feature","conclusion":"已润色","next_action":"人工复核","reply_draft":"请核对。","citation_ids":[]}'}}]}
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json=payload))
    issue = Issue(owner="a", repo="b", number=1, title="Crash", url="https://github.com/a/b/issues/1")
    evidence = [Evidence(id="issue-3", kind="issue", title="Crash", excerpt="same", url="https://github.com/a/b/issues/3")]
    base = AnalysisResult(issue=issue, category="bug", route=Route.DUPLICATE_REVIEW, confidence=0.8, evidence=evidence, citation_ids=["issue-3"], reply_draft="base")

    result = await LLMEnhancer(api_key="test", transport=transport).enhance(base)

    assert result.category == "bug"
    assert result.route is Route.DUPLICATE_REVIEW
    assert result.citation_ids == ["issue-3"]
    assert result.conclusion == "已润色"


@pytest.mark.asyncio
@pytest.mark.parametrize("payload", [{"choices": []}, {"choices": [{"message": {"content": None}}]}])
async def test_llm_enhancer_fails_closed_on_malformed_response_shape(payload):
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json=payload))
    issue = Issue(owner="a", repo="b", number=1, title="Question", url="https://github.com/a/b/issues/1")
    base = AnalysisResult(issue=issue, category="question", route=Route.NEEDS_INFO, confidence=0.5, reply_draft="base")

    with pytest.raises(ModelInvocationError, match="模型响应无效"):
        await LLMEnhancer(api_key="test", transport=transport).enhance(base)


@pytest.mark.asyncio
async def test_llm_enhancer_retries_transient_upstream_failure():
    calls = 0
    payload = {"choices": [{"message": {"content": '{"conclusion":"模型已处理","next_action":"复核","reply_draft":"模型回复"}'}}]}

    def handler(request):
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(503, json={"error": {"message": "temporary"}})
        return httpx.Response(200, json=payload)

    issue = Issue(owner="a", repo="b", number=1, title="Crash", url="https://github.com/a/b/issues/1")
    base = AnalysisResult(issue=issue, category="bug", route=Route.NEEDS_INFO, confidence=0.5, reply_draft="base")

    result = await LLMEnhancer(api_key="test", transport=httpx.MockTransport(handler)).enhance(base)

    assert calls == 2
    assert result.conclusion == "模型已处理"
    assert not result.warnings


@pytest.mark.asyncio
async def test_llm_enhancer_sends_exact_selected_model():
    requested_models = []
    payload = {"choices": [{"message": {"content": '{"conclusion":"V4 已处理","next_action":"复核","reply_draft":"回复"}'}}]}

    def handler(request):
        requested_models.append(__import__("json").loads(request.content)["model"])
        return httpx.Response(200, json=payload)

    issue = Issue(owner="a", repo="b", number=1, title="Crash", url="https://github.com/a/b/issues/1")
    base = AnalysisResult(issue=issue, category="bug", route=Route.NEEDS_INFO, confidence=0.5, reply_draft="base")

    result = await LLMEnhancer(
        api_key="test",
        model="deepseek-v4-pro",
        base_url="https://api.deepseek.com",
        transport=httpx.MockTransport(handler),
    ).enhance(base)

    assert requested_models == ["deepseek-v4-pro"]
    assert result.model_used == "deepseek-v4-pro"
    assert result.analysis_mode == "model"


@pytest.mark.asyncio
async def test_llm_enhancer_raises_after_transient_retry_is_exhausted():
    calls = 0

    def handler(request):
        nonlocal calls
        calls += 1
        return httpx.Response(503, json={"error": {"message": "temporary"}})

    issue = Issue(owner="a", repo="b", number=1, title="Crash", url="https://github.com/a/b/issues/1")
    base = AnalysisResult(issue=issue, category="bug", route=Route.NEEDS_INFO, confidence=0.5, reply_draft="base")

    with pytest.raises(ModelInvocationError, match="HTTP 503"):
        await LLMEnhancer(api_key="test", transport=httpx.MockTransport(handler)).enhance(base)

    assert calls == 2
