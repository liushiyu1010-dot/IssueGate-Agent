import asyncio

import pytest

from issuegate.agent import AgentTimeoutError, IssueGateAgent
from issuegate.clues import TechnicalClues
from issuegate.deepseek import ModelResponseError, ModelSchemaError, RetrievalPlan, SynthesisDraft
from issuegate.domain import AffectedCode, AnalysisMode, Evidence, EvidenceStatement, Issue, MaintainerDecision, MaintenancePlan, RootCauseHypothesis, Route


class FakeTools:
    def __init__(self, issue, docs=None, issues=None):
        self.issue = issue
        self.docs = docs or []
        self.issues = issues or []
        self.calls = []

    async def fetch_issue(self, url):
        self.calls.append("fetch")
        return self.issue

    async def search_docs(self, issue, query, methods=None):
        self.calls.append("docs")
        return self.docs

    async def search_issues(self, issue, query, methods=None):
        self.calls.append("issues")
        return self.issues

    async def search_discussion(self, issue):
        self.calls.append("discussion")
        return []

    async def search_code(self, issue, clues, query, methods=None):
        self.calls.append("code")
        return [Evidence(id="code-run", kind="code", repository=issue.repository, title="src/run.py", excerpt="def run(): pass", url="https://github.com/a/b/blob/abc/src/run.py", path="src/run.py", commit_sha="abc")]


@pytest.mark.asyncio
async def test_question_selects_docs_first():
    issue = Issue(owner="a", repo="b", number=1, title="How do I enable SSO?", body="Where is it?", url="https://github.com/a/b/issues/1")
    docs = [Evidence(id="doc-1", kind="document", repository="a/b", title="SSO", excerpt="Settings", url="https://github.com/a/b/blob/main/SSO.md")]
    tools = FakeTools(issue, docs=docs)
    result = await IssueGateAgent(tools).analyze("https://github.com/a/b/issues/1")
    assert tools.calls == ["fetch", "docs"]
    assert result.route is Route.DOCS_HELP


@pytest.mark.asyncio
async def test_bug_selects_history_first():
    issue = Issue(owner="a", repo="b", number=2, title="Export error", body="It crashes", url="https://github.com/a/b/issues/2")
    tools = FakeTools(issue)
    result = await IssueGateAgent(tools).analyze("https://github.com/a/b/issues/2")
    assert tools.calls == ["fetch", "issues"]
    assert result.route is Route.NEEDS_INFO


@pytest.mark.asyncio
async def test_budget_stops_optional_search_and_warns():
    issue = Issue(owner="a", repo="b", number=1, title="How do I enable SSO?", body="", url="https://github.com/a/b/issues/1")
    tools = FakeTools(issue)
    result = await IssueGateAgent(tools, max_tool_calls=1).analyze("https://github.com/a/b/issues/1")
    assert tools.calls == ["fetch"]
    assert result.tool_calls == 1
    assert any("预算" in warning for warning in result.warnings)


@pytest.mark.asyncio
async def test_total_deadline_cancels_slow_workflow():
    issue = Issue(owner="a", repo="b", number=1, title="How do I enable SSO?", url="https://github.com/a/b/issues/1")

    class SlowTools(FakeTools):
        async def fetch_issue(self, url):
            await asyncio.sleep(0.05)
            return await super().fetch_issue(url)

    with pytest.raises(AgentTimeoutError, match="总执行时限"):
        await IssueGateAgent(SlowTools(issue), max_elapsed_seconds=0.01).analyze(issue.url)


def test_model_workflow_has_budget_for_two_slow_model_stages():
    agent = IssueGateAgent(None, deepseek=FakeDeepSeek())
    assert agent.max_elapsed_seconds == 360
    assert IssueGateAgent(None).max_elapsed_seconds == 45
    assert IssueGateAgent(None, deepseek=FakeDeepSeek(), max_elapsed_seconds=7).max_elapsed_seconds == 7


class FakeDeepSeek:
    model = "deepseek-v4-pro"

    async def plan_retrieval(self, issue, clues):
        return RetrievalPlan(category="performance", clues=TechnicalClues(paths=["src/run.py"], benchmarks=["100 ms"]), evidence_gaps=["源码"], requested_tools=["history", "code"], queries=["runner performance", "src/run.py"])

    async def synthesize(self, issue, evidence, tool_records):
        return SynthesisDraft(
            decision=MaintainerDecision(summary="运行器存在可验证的性能退化", category="performance", disposition="ready_for_coding", priority="P1", impact_scope=["大任务"], evidence_sufficiency="sufficient", rationale=[EvidenceStatement(text="源码与基准支持定位", evidence_ids=["current-9", "code-run"])], maintainer_actions=["按方案修复并回归"]),
            maintenance_plan=MaintenancePlan(problem_mechanism="循环重复扫描集合", root_cause_hypotheses=[RootCauseHypothesis(description="重复扫描导致二次复杂度", evidence_ids=["code-run"], verification="运行基准", confidence=0.8)], affected_code=[AffectedCode(path="src/run.py", symbol="run", reason="热点循环", evidence_id="code-run", commit_sha="abc")], recommended_approach="维护增量集合", implementation_steps=["替换全量扫描"], test_plan=["增加性能回归测试"], acceptance_criteria=["基准耗时下降且功能测试通过"], risks=["集合状态一致性"]),
            reply_draft="已定位性能热点，建议进入开发。",
        )


@pytest.mark.asyncio
async def test_deepseek_graph_uses_dynamic_tools_confidence_and_full_elapsed_time():
    issue = Issue(owner="a", repo="b", number=9, title="Runner O(n^2)", body="src/run.py benchmark 100 ms", url="https://github.com/a/b/issues/9")
    tools = FakeTools(issue)
    result = await IssueGateAgent(tools, deepseek=FakeDeepSeek()).analyze(str(issue.url))
    assert tools.calls == ["fetch", "issues", "code"]
    assert result.tool_calls == 3
    assert result.analysis_mode.value == "deepseek"
    assert result.maintenance_plan.affected_code[0].path == "src/run.py"
    assert result.confidence == result.confidence_breakdown.total
    assert result.elapsed_ms >= result.model_latency_ms
    assert [item["tool"] for item in result.tool_trace] == ["fetch_issue", "history", "code"]
    assert result.timing_breakdown_ms["model_plan"] >= 0
    assert result.timing_breakdown_ms["model_synthesis"] >= 0
    assert result.timing_breakdown_ms["total"] == result.elapsed_ms


@pytest.mark.asyncio
async def test_docs_help_requires_directly_relevant_document():
    issue = Issue(owner="a", repo="b", number=10, title="How do I configure SSO?", body="Need SAML login", url="https://github.com/a/b/issues/10")
    irrelevant = Evidence(id="doc-x", kind="document", repository="a/b", title="CSV export", excerpt="How to export reports", url="https://github.com/a/b/blob/main/export.md")
    tools = FakeTools(issue, docs=[irrelevant])

    class DocsDeepSeek(FakeDeepSeek):
        async def plan_retrieval(self, issue, clues):
            return RetrievalPlan(category="question", clues=TechnicalClues(), evidence_gaps=[], requested_tools=["docs"], queries=["SSO SAML"])
        async def synthesize(self, issue, evidence, tool_records):
            return SynthesisDraft(
                decision=MaintainerDecision(summary="查阅文档", category="question", disposition="docs_help", priority="P3", impact_scope=[], evidence_sufficiency="sufficient", rationale=[EvidenceStatement(text="文档可回答", evidence_ids=["doc-x"])], maintainer_actions=["回复"]),
                maintenance_plan=None, reply_draft="请参考文档。"
            )

    result = await IssueGateAgent(tools, deepseek=DocsDeepSeek()).analyze(str(issue.url))
    assert result.route is Route.NEEDS_INFO
    assert any("直接相关" in gap for gap in result.missing_information)


@pytest.mark.asyncio
async def test_missing_code_downgrade_is_consistent_and_not_scored_as_localized():
    issue = Issue(owner="a", repo="b", number=9, title="Runner performance", body="src/run.py benchmark", url="https://github.com/a/b/issues/9")
    class NoCode(FakeTools):
        async def search_code(self, *args, methods=None):
            return []
    result = await IssueGateAgent(NoCode(issue), deepseek=FakeDeepSeek()).analyze(str(issue.url))
    assert result.route is Route.NEEDS_INFO
    assert result.confidence_breakdown.code_localization == 0
    assert result.confidence_breakdown.evidence_relevance < 1
    assert "已定位" not in result.reply_draft
    assert "修复并回归" not in result.next_action
    assert "核验" in result.conclusion
    assert result.maintenance_plan is None


@pytest.mark.asyncio
async def test_insufficient_evidence_triggers_replan_and_stops_with_reason():
    issue = Issue(owner="a", repo="b", number=9, title="Runner crash", body="something crashed", url="https://github.com/a/b/issues/9")

    class NoEvidence(FakeTools):
        async def search_issues(self, issue, query, methods=None):
            return []

        async def search_code(self, *args, methods=None):
            return []

    class ReplanDeepSeek(FakeDeepSeek):
        async def plan_retrieval(self, issue, clues):
            return RetrievalPlan(category="bug", clues=TechnicalClues(), evidence_gaps=[], requested_tools=["history"], queries=["runner crash"])

        async def synthesize(self, issue, evidence, tool_records):
            return SynthesisDraft(
                decision=MaintainerDecision(summary="证据不足", category="bug", disposition="needs_info", priority="P2", impact_scope=[], evidence_sufficiency="insufficient", rationale=[], maintainer_actions=["补充信息"]),
                maintenance_plan=None,
                reply_draft="请补充信息。",
            )

    result = await IssueGateAgent(NoEvidence(issue), deepseek=ReplanDeepSeek()).analyze(str(issue.url))

    assert result.replan_count >= 1
    assert result.stop_reason == "replan_limit"
    assert result.route is Route.NEEDS_INFO
    assert result.eval_trace


@pytest.mark.asyncio
async def test_model_cannot_route_duplicate_without_verified_duplicate_signal():
    issue = Issue(
        owner="a",
        repo="b",
        number=12,
        title="Export crashes with TypeError",
        body="Version: 1.2\nOS: Windows\nSteps: export\nExpected: file\nActual: TypeError",
        url="https://github.com/a/b/issues/12",
    )
    candidate = Evidence(
        id="issue-3",
        kind="issue",
        repository="a/b",
        title="Export crashes with TypeError",
        excerpt="Version 1.2 on Windows. Export raises TypeError.",
        url="https://github.com/a/b/issues/3",
        similarity_score=0.99,
        retrieval_method="hybrid",
        embedding_model="bge-m3",
        verified_duplicate=False,
    )

    class DuplicateDeepSeek(FakeDeepSeek):
        async def plan_retrieval(self, issue, clues):
            return RetrievalPlan(
                category="bug",
                clues=TechnicalClues(),
                evidence_gaps=[],
                requested_tools=["history"],
                queries=[issue.title],
            )

        async def synthesize(self, issue, evidence, tool_records):
            return SynthesisDraft(
                decision=MaintainerDecision(
                    summary="模型判断为重复问题",
                    category="bug",
                    disposition="duplicate_review",
                    priority="P2",
                    impact_scope=[],
                    evidence_sufficiency="sufficient",
                    rationale=[EvidenceStatement(text="候选高度相似", evidence_ids=["issue-3"])],
                    maintainer_actions=["关闭为重复问题"],
                ),
                maintenance_plan=None,
                reply_draft="该问题与 #3 重复。",
            )

    result = await IssueGateAgent(FakeTools(issue, issues=[candidate]), deepseek=DuplicateDeepSeek()).analyze(str(issue.url))

    assert result.route is Route.NEEDS_INFO
    assert result.related_issues == []
    assert result.possibly_related
    assert result.needs_human_review is True
    assert "重复" not in result.reply_draft


@pytest.mark.asyncio
async def test_schema_failure_is_propagated_instead_of_returning_rule_analysis():
    issue = Issue(owner="a", repo="b", number=13, title="Export crashes", body="TypeError", url="https://github.com/a/b/issues/13")

    class BrokenSynthesis(FakeDeepSeek):
        async def synthesize(self, issue, evidence, tool_records):
            raise ModelSchemaError("DeepSeek synthesis JSON schema invalid: decision(missing)")

    with pytest.raises(ModelSchemaError, match="decision"):
        await IssueGateAgent(FakeTools(issue), deepseek=BrokenSynthesis()).analyze(str(issue.url))


@pytest.mark.asyncio
async def test_synthesis_response_failure_is_propagated_instead_of_returning_rules():
    issue = Issue(owner="a", repo="b", number=14, title="Export crashes", body="TypeError", url="https://github.com/a/b/issues/14")

    class BrokenSynthesis(FakeDeepSeek):
        async def synthesize(self, issue, evidence, tool_records):
            raise ModelResponseError("模型返回结构化内容失败")

    with pytest.raises(ModelResponseError, match="模型返回结构化内容失败"):
        await IssueGateAgent(FakeTools(issue), deepseek=BrokenSynthesis()).analyze(str(issue.url))


@pytest.mark.asyncio
async def test_retrieval_planning_failure_is_propagated_instead_of_rule_search():
    issue = Issue(owner="a", repo="b", number=15, title="Export crashes", body="TypeError", url="https://github.com/a/b/issues/15")

    class BrokenPlanning(FakeDeepSeek):
        async def plan_retrieval(self, issue, clues):
            raise ModelResponseError("模型检索规划暂不可用")

    with pytest.raises(ModelResponseError, match="模型检索规划暂不可用"):
        await IssueGateAgent(FakeTools(issue), deepseek=BrokenPlanning()).analyze(str(issue.url))
