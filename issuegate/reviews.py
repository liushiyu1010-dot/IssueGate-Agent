from __future__ import annotations

from datetime import datetime, timezone
from uuid import uuid4

from issuegate.domain import AnalysisResult, HumanReviewDecision, RelatedIssue, Relation, ReviewDecisionRequest, Route
from issuegate.store import EvidenceStore


class ReviewConflict(ValueError):
    pass


class ReviewStore(EvidenceStore):
    """Server-owned analysis snapshots and local human decisions; no GitHub writes."""

    def save_analysis(self, result: AnalysisResult) -> AnalysisResult:
        result = result.model_copy(deep=True)
        result.analysis_id = uuid4().hex
        result.human_reviews = []
        with self._connect() as db:
            db.execute("INSERT INTO analysis_snapshots VALUES (?, ?)", (result.analysis_id, result.model_dump_json()))
            for candidate in result.possibly_related:
                review = HumanReviewDecision(
                    review_id=uuid4().hex, analysis_id=result.analysis_id,
                    repository=result.issue.repository, issue_number=result.issue.number,
                    candidate_issue_number=candidate.issue_number, evidence_id=candidate.evidence_id,
                )
                db.execute("INSERT INTO human_reviews VALUES (?, ?, ?, ?)", (review.review_id, review.analysis_id, review.model_dump_json(), 0))
        return self.read_analysis(result.analysis_id)

    def read_review(self, review_id: str) -> HumanReviewDecision:
        with self._connect() as db:
            row = db.execute("SELECT payload FROM human_reviews WHERE review_id = ?", (review_id,)).fetchone()
        if row is None:
            raise KeyError(review_id)
        return HumanReviewDecision.model_validate_json(row[0])

    def decide(self, review_id: str, decision: str, reviewer: str, reason: str, expected_version: int) -> AnalysisResult:
        request = ReviewDecisionRequest(decision=decision, reviewer=reviewer, reason=reason, expected_version=expected_version)
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT payload FROM human_reviews WHERE review_id = ?", (review_id,)).fetchone()
            if row is None:
                raise KeyError(review_id)
            review = HumanReviewDecision.model_validate_json(row[0])
            if review.version != request.expected_version:
                raise ReviewConflict("审核状态已更新，请刷新后重试")
            review.decision = request.decision
            review.reviewer = request.reviewer.strip() or "本地维护者"
            review.reason = request.reason.strip()
            review.reviewed_at = datetime.now(timezone.utc)
            review.version += 1
            db.execute("UPDATE human_reviews SET payload = ?, version = ? WHERE review_id = ?", (review.model_dump_json(), review.version, review_id))
        return self.read_analysis(review.analysis_id)

    def read_analysis(self, analysis_id: str) -> AnalysisResult:
        with self._connect() as db:
            row = db.execute("SELECT payload FROM analysis_snapshots WHERE analysis_id = ?", (analysis_id,)).fetchone()
            records = db.execute("SELECT payload FROM human_reviews WHERE analysis_id = ? ORDER BY rowid", (analysis_id,)).fetchall()
        if row is None:
            raise KeyError(analysis_id)
        result = AnalysisResult.model_validate_json(row[0])
        result.human_reviews = [HumanReviewDecision.model_validate_json(item[0]) for item in records]
        by_evidence = {item.evidence_id: item for item in result.human_reviews}
        confirmed = []
        for candidate in result.possibly_related:
            review = by_evidence[candidate.evidence_id]
            candidate.requires_human_review = review.decision == "pending"
            if review.decision == "confirmed_duplicate":
                confirmed.append(RelatedIssue(number=candidate.issue_number, title=candidate.title, url=candidate.url,
                    relation=Relation.CONFIRMED_DUPLICATE, reason="人工确认：" + (review.reason or "维护者已确认重复"), evidence_id=candidate.evidence_id))
        pending = any(item.decision == "pending" for item in result.human_reviews)
        candidate_reasons = {"semantic_related_candidate", "low_lexical_high_semantic", "存在可能相关的候选 Issue，需维护者确认是否重复", "语义检索发现词面不相关但语义相近的候选，需人工确认是否重复"}
        if not pending:
            result.human_review_reasons = [r for r in result.human_review_reasons if r not in candidate_reasons]
            result.secondary_actions = [a for a in result.secondary_actions if a != "review_related_issue"]
        result.needs_human_review = pending or bool(result.human_review_reasons)
        if confirmed:
            result.related_issues = [*result.related_issues, *confirmed]
            result.route = Route.DUPLICATE_REVIEW
            result.conclusion = "维护者已在本地人工确认重复；GitHub Issue 尚未修改。"
            result.next_action = "查看已确认的关联 Issue，由维护者决定 GitHub 后续操作"
            result.reply_draft = "经人工核对，本问题与 " + "、".join(f"#{r.number}" for r in confirmed) + " 重复。"
            result.maintenance_plan = None
            result.coding_packet = None
            result.secondary_actions = [a for a in result.secondary_actions if a != "request_more_info"]
            if result.decision:
                result.decision.disposition = "duplicate_review"
                result.decision.summary = result.conclusion
                result.decision.maintainer_actions = [result.next_action]
            result.citation_ids = list(dict.fromkeys([*result.citation_ids, *(r.evidence_id for r in confirmed)]))
        # Revalidate evidence constraints after projecting local decisions.
        return AnalysisResult.model_validate(result.model_dump())
