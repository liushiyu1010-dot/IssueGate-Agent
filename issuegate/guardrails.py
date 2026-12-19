from __future__ import annotations

from dataclasses import dataclass, field

from issuegate.domain import Evidence, Issue, MaintainerDecision, MaintenancePlan, Route


@dataclass
class GuardrailResult:
    decision: MaintainerDecision
    maintenance_plan: MaintenancePlan | None
    warnings: list[str] = field(default_factory=list)


def _meaningful_terms(text: str) -> set[str]:
    import re

    stop = {"how", "do", "i", "the", "a", "to", "with", "need", "configure", "文档", "如何", "怎么"}
    return {term for term in re.findall(r"[a-z0-9_+-]{2,}|[一-鿿]{2,}", text.lower()) if term not in stop}


def validate_grounding(
    decision: MaintainerDecision,
    plan: MaintenancePlan | None,
    issue: Issue,
    evidence: list[Evidence],
    sufficient_for_coding: bool = True,
) -> GuardrailResult:
    """Formalized grounding + admission guardrails.

    Every model-generated citation must trace back to a real retrieved Evidence,
    affected_code.path must match a verified code Evidence (and its commit_sha
    when both are present), and ready_for_coding must satisfy the deterministic
    admission constraints. Invalid claims are stripped rather than returned.
    """
    known = {item.id for item in evidence}
    code_by_id = {item.id: item for item in evidence if item.kind == "code"}
    warnings: list[str] = []

    # 1. Ground rationale statements to real evidence ids.
    decision.rationale = [item for item in decision.rationale if item.evidence_ids and set(item.evidence_ids) <= known]

    # 2. Ground root-cause hypotheses and affected code.
    if plan:
        plan.root_cause_hypotheses = [item for item in plan.root_cause_hypotheses if item.evidence_ids and set(item.evidence_ids) <= known]
        grounded_code: list = []
        for affected in plan.affected_code:
            source = code_by_id.get(affected.evidence_id)
            if source is None or source.path != affected.path:
                continue
            if affected.commit_sha and source.commit_sha and affected.commit_sha != source.commit_sha:
                continue
            grounded_code.append(affected)
        plan.affected_code = grounded_code

    # 3. docs_help must cite a document directly relevant to the issue.
    if decision.disposition == "docs_help":
        issue_terms = _meaningful_terms(issue.text)
        cited_docs = [item for item in evidence if item.kind == "document" and any(item.id in statement.evidence_ids for statement in decision.rationale)]
        directly_relevant = any(issue_terms & _meaningful_terms(f"{item.title} {item.excerpt}") for item in cited_docs)
        if not directly_relevant:
            decision.disposition = "needs_info"
            decision.evidence_sufficiency = "partial"
            decision.evidence_gaps = list(dict.fromkeys([*decision.evidence_gaps, "缺少与当前问题直接相关的文档证据"]))
            decision.rationale = [item for item in decision.rationale if not set(item.evidence_ids) & {doc.id for doc in cited_docs}]
            warnings.append("文档引用与当前问题缺少直接关联，已取消文档答疑结论")

    # 4. ready_for_coding admission: verifiable code + test + acceptance, PLUS
    #    deterministic code evidence (sufficient_for_coding) and the model's own
    #    "sufficient" self-assessment. This is the V5 evidence-sufficiency gate —
    #    a model must not claim ready_for_coding while admitting partial evidence
    #    or while lacking code evidence that matches the issue.
    if decision.disposition == "ready_for_coding":
        coding_gaps: list[str] = []
        if not plan or not plan.affected_code or not plan.test_plan or not plan.acceptance_criteria:
            coding_gaps.append("需要可验证的代码位置、测试与验收标准")
        if not sufficient_for_coding:
            coding_gaps.append("缺少与问题直接相关的代码证据")
        if decision.evidence_sufficiency != "sufficient":
            coding_gaps.append(f"证据充分性为 {decision.evidence_sufficiency}，未达 sufficient")
        if coding_gaps:
            decision.disposition = "needs_info"
            decision.evidence_sufficiency = "partial"
            decision.evidence_gaps = list(dict.fromkeys([*decision.evidence_gaps, *coding_gaps]))
            plan = None
            warnings.append("开发准入约束未满足，已降级为需要补充证据")

    return GuardrailResult(decision=decision, maintenance_plan=plan, warnings=warnings)


def human_review_reasons(result) -> list[str]:
    """Deterministic human-review triggers for a completed AnalysisResult."""
    from issuegate.domain import Relation, Route

    reasons: list[str] = []
    if result.route is Route.DUPLICATE_REVIEW and any(item.relation is Relation.POSSIBLY_RELATED for item in result.related_issues):
        reasons.append("存在可能重复的关联 Issue，需维护者确认是否为 confirmed_duplicate")
    if result.possibly_related:
        reasons.append("存在可能相关的候选 Issue，需维护者确认是否重复")
        if any(getattr(item, "semantic_rescue", False) for item in result.possibly_related):
            reasons.append("语义检索发现词面不相关但语义相近的候选，需人工确认是否重复")
    if result.confidence < 0.5:
        reasons.append("整体置信度较低")
    if result.route is Route.READY_FOR_CODING and (result.confidence < 0.7 or result.stop_reason in {"budget_exhausted", "replan_limit", "timeout"}):
        reasons.append("临界准入，或证据因预算/时限提前停止")
    if result.maintenance_plan and any(hypothesis.confidence < 0.6 for hypothesis in result.maintenance_plan.root_cause_hypotheses):
        reasons.append("根因假设置信度较低")
    return reasons
