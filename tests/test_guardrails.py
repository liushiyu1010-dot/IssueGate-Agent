from issuegate.domain import (
    AffectedCode,
    Evidence,
    EvidenceStatement,
    Issue,
    MaintainerDecision,
    MaintenancePlan,
    Relation,
    RelatedIssue,
    Route,
    AnalysisResult,
)
from issuegate.guardrails import human_review_reasons, validate_grounding


def _issue(title="Crash", body="it crashes"):
    return Issue(owner="a", repo="b", number=1, title=title, body=body, url="https://github.com/a/b/issues/1")


def _evidence(id_, kind="code", path="src/run.py", commit_sha="abc"):
    return Evidence(id=id_, kind=kind, title=path, excerpt="def run(): pass", url=f"https://github.com/a/b/blob/{commit_sha}/{path}", path=path, commit_sha=commit_sha)


def _decision(disposition="needs_info", rationale_ids=None):
    return MaintainerDecision(
        summary="s", category="bug", disposition=disposition, priority="P2",
        impact_scope=[], evidence_sufficiency="sufficient",
        rationale=[EvidenceStatement(text="t", evidence_ids=rationale_ids or [])],
        maintainer_actions=["复核"],
    )


def test_strips_rationale_with_unknown_evidence():
    decision = MaintainerDecision(
        summary="s", category="bug", disposition="needs_info", priority="P2",
        impact_scope=[], evidence_sufficiency="sufficient",
        rationale=[
            EvidenceStatement(text="bad", evidence_ids=["missing"]),
            EvidenceStatement(text="good", evidence_ids=["code-1"]),
        ],
        maintainer_actions=["复核"],
    )
    evidence = [_evidence("code-1")]
    result = validate_grounding(decision, None, _issue(), evidence)
    assert [item.evidence_ids for item in result.decision.rationale] == [["code-1"]]


def _plan_with_code(*code_items):
    return MaintenancePlan(
        problem_mechanism="m", recommended_approach="r",
        affected_code=list(code_items),
        implementation_steps=["s"], test_plan=["t"], acceptance_criteria=["a"],
    )


def test_strips_affected_code_with_wrong_path():
    plan = _plan_with_code(
        AffectedCode(path="src/run.py", reason="ok", evidence_id="code-1"),
        AffectedCode(path="src/other.py", reason="bad", evidence_id="code-1"),
    )
    evidence = [_evidence("code-1", path="src/run.py")]
    result = validate_grounding(_decision("ready_for_coding"), plan, _issue(), evidence)
    assert [item.path for item in result.maintenance_plan.affected_code] == ["src/run.py"]


def test_strips_affected_code_with_wrong_commit_sha():
    plan = _plan_with_code(
        AffectedCode(path="src/run.py", reason="ok", evidence_id="code-1", commit_sha="abc"),
        AffectedCode(path="src/run.py", reason="bad", evidence_id="code-1", commit_sha="wrong"),
    )
    evidence = [_evidence("code-1", commit_sha="abc")]
    result = validate_grounding(_decision("ready_for_coding"), plan, _issue(), evidence)
    assert [item.commit_sha for item in result.maintenance_plan.affected_code] == ["abc"]


def test_downgrades_ready_for_coding_without_plan():
    result = validate_grounding(_decision("ready_for_coding"), None, _issue(), [])
    assert result.decision.disposition == "needs_info"
    assert result.warnings


def test_downgrades_ready_for_coding_with_partial_evidence():
    # V5 evidence-sufficiency gate: a model must not claim ready_for_coding while
    # admitting partial evidence (the V4 feature-32076 over-development failure).
    decision = MaintainerDecision(
        summary="s", category="feature", disposition="ready_for_coding", priority="P2",
        impact_scope=[], evidence_sufficiency="partial",
        rationale=[EvidenceStatement(text="t", evidence_ids=["issue-1"])],
        maintainer_actions=["开发"],
    )
    plan = _plan_with_code(AffectedCode(path="src/x.py", reason="ok", evidence_id="code-1"))
    evidence = [_evidence("code-1", path="src/x.py"), _evidence("issue-1", kind="issue")]
    result = validate_grounding(decision, plan, _issue(), evidence, sufficient_for_coding=True)
    assert result.decision.disposition == "needs_info"
    assert result.maintenance_plan is None
    assert any("partial" in gap for gap in result.decision.evidence_gaps)


def test_downgrades_ready_for_coding_without_code_evidence():
    decision = MaintainerDecision(
        summary="s", category="feature", disposition="ready_for_coding", priority="P2",
        impact_scope=[], evidence_sufficiency="sufficient",
        rationale=[EvidenceStatement(text="t", evidence_ids=["issue-1"])],
        maintainer_actions=["开发"],
    )
    plan = _plan_with_code(AffectedCode(path="src/x.py", reason="ok", evidence_id="code-1"))
    evidence = [_evidence("issue-1", kind="issue")]
    result = validate_grounding(decision, plan, _issue(), evidence, sufficient_for_coding=False)
    assert result.decision.disposition == "needs_info"
    assert result.maintenance_plan is None


def test_downgrades_docs_help_with_irrelevant_document():
    decision = _decision("docs_help", rationale_ids=["doc-1"])
    irrelevant = _evidence("doc-1", kind="document", path="docs/export.md")
    result = validate_grounding(decision, None, _issue("How to configure SSO", "SAML login"), [irrelevant])
    assert result.decision.disposition == "needs_info"


def test_human_review_flags_possible_duplicate():
    issue = _issue()
    related = RelatedIssue(number=3, title="Crash", url="https://github.com/a/b/issues/3", relation=Relation.POSSIBLY_RELATED, reason="similar", evidence_id="issue-3")
    evidence = Evidence(id="issue-3", kind="issue", title="Crash", excerpt="crash", url="https://github.com/a/b/issues/3")
    result = AnalysisResult(issue=issue, category="bug", route=Route.DUPLICATE_REVIEW, confidence=0.8, related_issues=[related], evidence=[evidence], reply_draft="复核")
    reasons = human_review_reasons(result)
    assert any("confirmed_duplicate" in reason for reason in reasons)
