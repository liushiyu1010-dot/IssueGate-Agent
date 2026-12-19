from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field, HttpUrl, model_validator


class Route(str, Enum):
    DOCS_HELP = "docs_help"
    NEEDS_INFO = "needs_info"
    DUPLICATE_REVIEW = "duplicate_review"
    READY_FOR_CODING = "ready_for_coding"
    DECLINE = "decline"


class Relation(str, Enum):
    CONFIRMED_DUPLICATE = "confirmed_duplicate"
    POSSIBLY_RELATED = "possibly_related"
    NO_CLEAR_RELATION = "no_clear_relation"


class AnalysisMode(str, Enum):
    RULES = "rules"
    MODEL = "model"
    DEEPSEEK = "deepseek"
    RULE_FALLBACK = "rule_fallback"


class Issue(BaseModel):
    owner: str
    repo: str
    number: int = Field(gt=0)
    title: str
    body: str = ""
    url: HttpUrl
    state: str = "open"
    labels: list[str] = Field(default_factory=list)
    created_at: datetime | None = None

    @property
    def repository(self) -> str:
        return f"{self.owner}/{self.repo}"

    @property
    def text(self) -> str:
        return f"{self.title}\n{self.body}".strip()


class Evidence(BaseModel):
    id: str
    kind: Literal["issue", "document", "current_issue", "discussion", "code", "repository"]
    title: str
    excerpt: str
    url: HttpUrl
    repository: str = ""
    created_at: datetime | None = None
    score: float = 0.0
    verified_duplicate: bool = False
    path: str | None = None
    line_start: int | None = Field(default=None, gt=0)
    line_end: int | None = Field(default=None, gt=0)
    commit_sha: str | None = None
    retrieved_at: datetime | None = None
    # Hybrid RAG additions — all optional for backward compatibility.
    source: Literal["github_search", "fts5", "vector", "hybrid", "direct"] | None = None
    chunk_index: int | None = Field(default=None, ge=0)
    chunk_total: int | None = Field(default=None, ge=0)
    heading_path: str | None = None
    symbol: str | None = None
    language: str | None = None
    content_hash: str | None = None
    similarity_score: float | None = None
    retrieval_method: Literal["bm25", "vector", "hybrid", "direct"] | None = None
    embedding_model: str | None = None


class RelatedIssue(BaseModel):
    number: int
    title: str
    url: HttpUrl
    relation: Relation
    reason: str
    evidence_id: str
    lexical_similarity: float | None = None
    semantic_similarity: float | None = None
    semantic_rescue: bool = False
    retrieval_method: str | None = None


class RelatedCandidate(BaseModel):
    """A possibly-related issue surfaced as a candidate, NOT a duplicate decision.

    V3 separates "candidate generation" from "duplicate decision": a
    RelatedCandidate is always possibly_related, never confirmed_duplicate, and
    never changes the primary route by itself.
    """

    issue_number: int
    title: str
    url: HttpUrl
    relation: Relation
    relation_score: float
    lexical_similarity: float | None = None
    semantic_similarity: float | None = None
    retrieval_method: str | None = None
    semantic_rescue: bool = False
    evidence_id: str
    reason: str
    requires_human_review: bool = True
    verified_duplicate: bool = False


class CodingPacket(BaseModel):
    summary: str
    affected_version: str | None = None
    environment: str | None = None
    reproduction_steps: list[str] = Field(default_factory=list)
    expected_behavior: str | None = None
    actual_behavior: str | None = None
    acceptance_criteria: list[str] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)


class EvidenceStatement(BaseModel):
    text: str
    evidence_ids: list[str] = Field(default_factory=list)


class MaintainerDecision(BaseModel):
    summary: str = Field(description="用一至三句话概括问题与处理建议；详细依据放入 rationale。")
    category: Literal["bug", "performance", "feature", "question", "documentation", "test_flake", "unknown"]
    disposition: Literal["ready_for_coding", "needs_info", "duplicate_review", "docs_help", "decline"]
    priority: Literal["P0", "P1", "P2", "P3"]
    impact_scope: list[str] = Field(default_factory=list)
    evidence_sufficiency: Literal["sufficient", "partial", "insufficient"]
    evidence_gaps: list[str] = Field(default_factory=list)
    rationale: list[EvidenceStatement] = Field(default_factory=list)
    maintainer_actions: list[str] = Field(default_factory=list)


class RootCauseHypothesis(BaseModel):
    description: str
    evidence_ids: list[str] = Field(default_factory=list)
    counter_evidence: list[str] = Field(default_factory=list)
    verification: str
    confidence: float = Field(ge=0, le=1)
    label: Literal["hypothesis"] = "hypothesis"


class AffectedCode(BaseModel):
    path: str
    symbol: str | None = None
    reason: str
    evidence_id: str
    commit_sha: str | None = None


class MaintenancePlan(BaseModel):
    problem_mechanism: str
    root_cause_hypotheses: list[RootCauseHypothesis] = Field(default_factory=list, max_length=3)
    affected_code: list[AffectedCode] = Field(default_factory=list)
    recommended_approach: str
    alternative_approaches: list[str] = Field(default_factory=list, max_length=2)
    implementation_steps: list[str] = Field(default_factory=list)
    test_plan: list[str] = Field(default_factory=list)
    acceptance_criteria: list[str] = Field(default_factory=list)
    risks: list[str] = Field(default_factory=list)
    open_questions: list[str] = Field(default_factory=list)
    coding_agent_packet: dict[str, object] = Field(default_factory=dict)


class ConfidenceBreakdown(BaseModel):
    classification: float = Field(ge=0, le=1)
    completeness: float = Field(ge=0, le=1)
    evidence_relevance: float = Field(ge=0, le=1)
    code_localization: float = Field(ge=0, le=1)
    constraint_satisfaction: float = Field(ge=0, le=1)

    @property
    def total(self) -> float:
        return round(
            self.classification * 0.2
            + self.completeness * 0.2
            + self.evidence_relevance * 0.3
            + self.code_localization * 0.2
            + self.constraint_satisfaction * 0.1,
            4,
        )


class EvidenceAssessment(BaseModel):
    """Deterministic split of "enough to answer" vs "enough to code".

    V5 separates the two because V4's `evaluate_evidence` used a single
    `sufficient` (any required evidence type) that let a feature issue with
    partial evidence slip through to ready_for_coding.
    """

    sufficient_for_resolution: bool = False
    sufficient_for_coding: bool = False
    missing_evidence: list[str] = Field(default_factory=list)
    supporting_evidence_ids: list[str] = Field(default_factory=list)
    conflicting_evidence_ids: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0.0, ge=0, le=1)
    recommended_next_action: Literal[
        "answer_from_docs", "request_more_info", "retrieve_more",
        "inspect_code", "review_related_issue", "prepare_implementation_plan",
    ] | None = None


class AgentDecision(BaseModel):
    """Explicit STOP / CONTINUE decision the agent makes each round (V5.2).

    Replaces the implicit "stop_reason is None" loop control so the agent states
    *why* it stops or continues and *what* it will do next, instead of only
    relying on max_replans / max_tool_calls as a hard ceiling.
    """

    decision: Literal["stop", "continue"]
    reason: str
    next_action: Literal[
        "answer_from_docs", "request_more_info", "retrieve_more",
        "inspect_code", "review_related_issue", "prepare_implementation_plan",
    ] | None = None
    final_action: Literal[
        "docs_help", "needs_info", "ready_for_coding", "decline", "duplicate_review",
    ] | None = None
    missing_evidence: list[str] = Field(default_factory=list)
    supporting_evidence_ids: list[str] = Field(default_factory=list)
    budget_state: dict[str, int] = Field(default_factory=dict)


class AnalysisRequest(BaseModel):
    issue_url: str = Field(min_length=1, max_length=2048)
    github_token: str | None = Field(default=None, repr=False, max_length=512)
    model: str | None = Field(default=None, max_length=100)
    demo: bool = False


class ModelOption(BaseModel):
    id: str
    name: str
    description: str
    recommended: bool = False


class ModelCatalog(BaseModel):
    models: list[ModelOption]
    default_model: str | None = None
    source: Literal["remote", "verified", "fallback"]
    llm_enabled: bool
    message: str


class HumanReviewDecision(BaseModel):
    review_id: str
    analysis_id: str
    repository: str
    issue_number: int
    candidate_issue_number: int
    evidence_id: str
    decision: Literal["pending", "confirmed_duplicate", "rejected_duplicate"] = "pending"
    source: Literal["human"] = "human"
    reviewer: str = ""
    reviewed_at: datetime | None = None
    reason: str = ""
    version: int = 0


class ReviewDecisionRequest(BaseModel):
    decision: Literal["confirmed_duplicate", "rejected_duplicate"]
    reviewer: str = Field(default="本地维护者", min_length=1, max_length=100)
    reason: str = Field(default="", max_length=2000)
    expected_version: int = Field(ge=0)


class AnalysisResult(BaseModel):
    issue: Issue
    category: Literal["bug", "performance", "feature", "question", "documentation", "test_flake", "unknown"]
    route: Route
    confidence: float = Field(ge=0, le=1)
    missing_information: list[str] = Field(default_factory=list)
    related_issues: list[RelatedIssue] = Field(default_factory=list)
    possibly_related: list[RelatedCandidate] = Field(default_factory=list)
    evidence: list[Evidence] = Field(default_factory=list)
    citation_ids: list[str] = Field(default_factory=list)
    conclusion: str = ""
    next_action: str = ""
    reply_draft: str
    coding_packet: CodingPacket | None = None
    tool_calls: int = Field(default=0, ge=0)
    elapsed_ms: int = Field(default=0, ge=0)
    analysis_mode: AnalysisMode = AnalysisMode.RULES
    model_used: str | None = None
    model_latency_ms: int | None = Field(default=None, ge=0)
    decision: MaintainerDecision | None = None
    maintenance_plan: MaintenancePlan | None = None
    confidence_breakdown: ConfidenceBreakdown | None = None
    warnings: list[str] = Field(default_factory=list)
    tool_trace: list[dict[str, object]] = Field(default_factory=list)
    timing_breakdown_ms: dict[str, int] = Field(default_factory=dict)
    model_calls: list[dict[str, object]] = Field(default_factory=list)
    stop_reason: str | None = None
    needs_human_review: bool = False
    human_review_reasons: list[str] = Field(default_factory=list)
    secondary_actions: list[str] = Field(default_factory=list)
    eval_trace: list[dict[str, object]] = Field(default_factory=list)
    retrieval_methods_used: list[str] = Field(default_factory=list)
    semantic_query_count: int = Field(default=0, ge=0)
    vector_hit_count: int = Field(default=0, ge=0)
    embedding_provider: str | None = None
    semantic_embedding_ms: int = Field(default=0, ge=0)
    vector_search_ms: int = Field(default=0, ge=0)
    semantic_query_cache_hits: int = Field(default=0, ge=0)
    replan_count: int = Field(default=0, ge=0)
    analysis_id: str | None = None
    human_reviews: list[HumanReviewDecision] = Field(default_factory=list)

    @model_validator(mode="after")
    def citations_must_exist(self) -> "AnalysisResult":
        evidence_ids = [item.id for item in self.evidence]
        known = set(evidence_ids)
        if len(known) != len(evidence_ids):
            raise ValueError("Duplicate evidence IDs")
        unknown = set(self.citation_ids) - known
        unknown |= {item.evidence_id for item in self.related_issues} - known
        unknown |= {item.evidence_id for item in self.possibly_related} - known
        if self.coding_packet:
            unknown |= set(self.coding_packet.evidence_ids) - known
        if self.decision:
            for statement in self.decision.rationale:
                unknown |= set(statement.evidence_ids) - known
        if self.maintenance_plan:
            for hypothesis in self.maintenance_plan.root_cause_hypotheses:
                unknown |= set(hypothesis.evidence_ids) - known
            unknown |= {item.evidence_id for item in self.maintenance_plan.affected_code} - known
        if unknown:
            raise ValueError(f"Unknown citation IDs: {', '.join(sorted(unknown))}")
        if self.analysis_mode is AnalysisMode.RULE_FALLBACK and self.maintenance_plan:
            raise ValueError("fallback result cannot include a maintenance plan")
        if self.maintenance_plan:
            code_by_id = {item.id: item for item in self.evidence if item.kind == "code"}
            for affected in self.maintenance_plan.affected_code:
                source = code_by_id.get(affected.evidence_id)
                if source is None or source.path != affected.path:
                    raise ValueError("affected path must match verified code evidence")
            if self.route is Route.READY_FOR_CODING and (
                not self.maintenance_plan.affected_code
                or not self.maintenance_plan.implementation_steps
                or not self.maintenance_plan.test_plan
                or not self.maintenance_plan.acceptance_criteria
            ):
                raise ValueError("ready_for_coding requires code evidence, implementation steps, tests, and acceptance criteria")
        return self
