import pytest

from issuegate.domain import (
    AffectedCode,
    AnalysisMode,
    AnalysisResult,
    ConfidenceBreakdown,
    Evidence,
    EvidenceStatement,
    Issue,
    MaintainerDecision,
    MaintenancePlan,
    RelatedIssue,
    Relation,
    RootCauseHypothesis,
    Route,
)


def test_route_supports_explicit_decline():
    assert Route("decline") is Route.DECLINE


def test_issue_and_result_serialize_with_valid_evidence():
    issue = Issue(owner="acme", repo="demo", number=7, title="Crash", body="Steps", url="https://github.com/acme/demo/issues/7")
    evidence = Evidence(id="issue-7", kind="issue", title="Crash", excerpt="Steps", url=issue.url)
    result = AnalysisResult(issue=issue, category="bug", route=Route.NEEDS_INFO, confidence=0.8, evidence=[evidence], citation_ids=["issue-7"], reply_draft="请补充版本。")
    assert result.model_dump(mode="json")["route"] == "needs_info"


def test_result_rejects_unknown_citation_id():
    issue = Issue(owner="acme", repo="demo", number=7, title="Crash", body="", url="https://github.com/acme/demo/issues/7")
    with pytest.raises(ValueError, match="Unknown citation"):
        AnalysisResult(issue=issue, category="bug", route=Route.NEEDS_INFO, confidence=0.4, citation_ids=["missing"], reply_draft="请补充信息。")


def test_result_rejects_duplicate_evidence_ids():
    issue = Issue(owner="acme", repo="demo", number=7, title="Crash", url="https://github.com/acme/demo/issues/7")
    evidence = Evidence(id="issue-3", kind="issue", title="Crash", excerpt="same", url="https://github.com/acme/demo/issues/3")
    with pytest.raises(ValueError, match="Duplicate evidence IDs"):
        AnalysisResult(issue=issue, category="bug", route=Route.DUPLICATE_REVIEW, confidence=0.8, evidence=[evidence, evidence], reply_draft="复核。")


def test_result_rejects_related_issue_with_unknown_evidence_id():
    issue = Issue(owner="acme", repo="demo", number=7, title="Crash", url="https://github.com/acme/demo/issues/7")
    related = RelatedIssue(number=3, title="Crash", url="https://github.com/acme/demo/issues/3", relation=Relation.POSSIBLY_RELATED, reason="相似", evidence_id="missing")
    with pytest.raises(ValueError, match="Unknown citation"):
        AnalysisResult(issue=issue, category="bug", route=Route.DUPLICATE_REVIEW, confidence=0.8, related_issues=[related], reply_draft="复核。")


def test_evidence_rejects_non_http_url():
    with pytest.raises(ValueError, match="http.*https"):
        Evidence(id="doc-1", kind="document", title="Guide", excerpt="text", url="javascript:alert(1)")


def test_confidence_total_is_derived_from_components():
    score = ConfidenceBreakdown(
        classification=0.9,
        completeness=0.8,
        evidence_relevance=1.0,
        code_localization=1.0,
        constraint_satisfaction=1.0,
    )
    assert score.total == pytest.approx(0.94)


def test_ready_plan_requires_code_evidence_reference():
    issue = Issue(owner="acme", repo="demo", number=7, title="Crash", url="https://github.com/acme/demo/issues/7")
    decision = MaintainerDecision(
        summary="修复导出崩溃",
        category="bug",
        disposition="ready_for_coding",
        priority="P1",
        impact_scope=["CSV 导出用户"],
        evidence_sufficiency="sufficient",
        rationale=[EvidenceStatement(text="堆栈指向导出函数", evidence_ids=["current-7"])],
        maintainer_actions=["复核代码位置"],
    )
    plan = MaintenancePlan(
        problem_mechanism="待验证的空值处理缺陷",
        root_cause_hypotheses=[RootCauseHypothesis(description="空值未处理", evidence_ids=["current-7"], verification="运行复现测试", confidence=0.7)],
        affected_code=[AffectedCode(path="src/export.py", symbol="export", reason="堆栈位置", evidence_id="missing")],
        recommended_approach="增加空值分支",
        implementation_steps=["修改 export 的空值处理"],
        test_plan=["新增空值导出测试"],
        acceptance_criteria=["原复现测试通过"],
    )
    evidence = Evidence(id="current-7", kind="current_issue", title="Crash", excerpt="stack", url=issue.url)

    with pytest.raises(ValueError, match="Unknown citation|code evidence"):
        AnalysisResult(issue=issue, category="bug", route=Route.READY_FOR_CODING, confidence=0.8, evidence=[evidence], reply_draft="已受理", analysis_mode=AnalysisMode.DEEPSEEK, decision=decision, maintenance_plan=plan)


def test_rule_fallback_cannot_include_maintenance_plan():
    issue = Issue(owner="acme", repo="demo", number=7, title="Crash", url="https://github.com/acme/demo/issues/7")
    plan = MaintenancePlan(problem_mechanism="猜测", recommended_approach="修改", implementation_steps=["修改"], test_plan=["测试"], acceptance_criteria=["通过"])
    with pytest.raises(ValueError, match="fallback"):
        AnalysisResult(issue=issue, category="bug", route=Route.NEEDS_INFO, confidence=0.4, reply_draft="补充信息", analysis_mode=AnalysisMode.RULE_FALLBACK, maintenance_plan=plan)
