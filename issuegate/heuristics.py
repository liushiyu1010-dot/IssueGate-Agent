from __future__ import annotations

import re
from difflib import SequenceMatcher

from issuegate.domain import AnalysisResult, CodingPacket, Evidence, Issue, RelatedCandidate, RelatedIssue, Relation, Route
from issuegate.confidence import calculate_confidence


BUG_WORDS = ("bug", "error", "exception", "traceback", "crash", "failed", "failure", "报错", "异常", "崩溃", "失败", "无法")
PERFORMANCE_WORDS = ("performance", "regression", "slow", "latency", "throughput", "benchmark", "o(n", "性能", "耗时", "延迟", "吞吐")
TEST_FLAKE_WORDS = ("flaky", "flake", "intermittent", "non-deterministic", "nondeterministic", "偶现", "不稳定", "随机失败")
FEATURE_WORDS = ("feature", "request", "proposal", "enhancement", "建议", "需求", "支持")
QUESTION_WORDS = ("how ", "how?", "why ", "question", "help", "怎么", "如何", "请问", "为什么")
DOC_WORDS = ("documentation", "docs", "readme", "typo", "文档", "错别字")


def classify_issue(issue: Issue) -> str:
    text = issue.text.lower()
    labels = " ".join(issue.labels).lower()
    if any(word in labels for word in ("flaky", "test flake")) or any(word in text for word in TEST_FLAKE_WORDS):
        return "test_flake"
    if any(word in labels for word in ("performance", "perf")) or any(word in text for word in PERFORMANCE_WORDS):
        return "performance"
    if any(word in labels for word in ("bug", "type: bug")) or any(word in text for word in BUG_WORDS):
        return "bug"
    if any(word in labels for word in ("enhancement", "feature")) or any(word in text for word in FEATURE_WORDS):
        return "feature"
    if any(word in labels for word in ("documentation", "docs")) or any(word in text for word in DOC_WORDS):
        return "documentation"
    if "?" in text or any(word in text for word in QUESTION_WORDS):
        return "question"
    return "unknown"


def _has(text: str, patterns: tuple[str, ...]) -> bool:
    lowered = text.lower()
    return any(pattern in lowered for pattern in patterns)


def missing_information(issue: Issue, category: str | None = None) -> list[str]:
    category = category or classify_issue(issue)
    if category != "bug":
        return []
    text = issue.body.lower()
    checks = [
        ("版本", bool(re.search(r"(?:version|版本|v)\s*[:：]?\s*v?\d+(?:\.\d+)*", text))),
        ("运行环境或操作系统", _has(text, ("windows", "linux", "macos", "mac os", "ubuntu", "docker", "环境", "操作系统", "os:"))),
        ("复现步骤", _has(text, ("steps to reproduce", "reproduction", "steps:", "复现步骤", "如何复现"))),
        ("预期行为", _has(text, ("expected", "预期"))),
        ("实际行为或完整报错", _has(text, ("actual", "实际", "traceback", "stack trace", "exception", "error", "报错", "错误栈"))),
    ]
    return [label for label, present in checks if not present]


def _tokens(text: str) -> set[str]:
    return {token for token in re.findall(r"[a-z0-9_\-]+|[\u4e00-\u9fff]{2,}", text.lower()) if len(token) > 1 and token not in {"issue", "with", "from", "this", "that"}}


def _similarity(issue: Issue, candidate: Evidence) -> float:
    title_ratio = SequenceMatcher(None, issue.title.lower(), candidate.title.lower()).ratio()
    left, right = _tokens(issue.text), _tokens(f"{candidate.title} {candidate.excerpt}")
    overlap = len(left & right) / max(1, len(left | right))
    return 0.65 * title_ratio + 0.35 * overlap


def _version(text: str) -> str | None:
    match = re.search(r"(?:version|版本|\bv)\s*[:：]?\s*v?(\d+(?:\.\d+)*)", text, re.IGNORECASE)
    return match.group(1) if match else None


# Semantic similarity threshold for "semantic rescue": lexical relation below
# 0.35 but a real semantic embedding (BGE-M3) above this is surfaced as
# possibly_related. Chosen from the Phase 8 threshold analysis (see
# docs/development/2026-09-14-phase8-product-closure.md): positives 0.48-0.74,
# unrelated distractors <=0.42, hard negatives 0.69-0.79. 0.45 catches all
# positives while surfacing hard negatives for human review (never confirming).
SEMANTIC_RELATION_THRESHOLD = 0.45

# Only these embedding models count as real semantic signals. The lexical hash
# fallback ("hash-lexical") must NOT masquerade as semantic.
SEMANTIC_MODELS = {"bge-m3"}


def _is_semantic(candidate: Evidence, semantic_relation_enabled: bool) -> bool:
    return (
        semantic_relation_enabled
        and candidate.embedding_model in SEMANTIC_MODELS
        and candidate.similarity_score is not None
    )


def _relation(issue: Issue, candidate: Evidence, semantic_relation_enabled: bool = True) -> tuple[Relation, float, dict[str, object]]:
    lexical = _similarity(issue, candidate)
    semantic = candidate.similarity_score if _is_semantic(candidate, semantic_relation_enabled) else None
    issue_version = _version(issue.text)
    candidate_text = f"{candidate.title}\n{candidate.excerpt}"
    candidate_version = _version(candidate_text)
    versions_match = bool(issue_version and candidate_version and issue_version == candidate_version)
    signals: dict[str, object] = {
        "lexical_similarity": round(lexical, 4),
        "semantic_similarity": round(semantic, 4) if semantic is not None else None,
        "retrieval_method": candidate.retrieval_method,
        "semantic_rescue": False,
    }
    # Red line: confirmed_duplicate requires the explicit verified_duplicate
    # marker; semantic similarity never promotes to confirmed.
    if lexical >= 0.58 and versions_match and candidate.verified_duplicate:
        return Relation.CONFIRMED_DUPLICATE, max(lexical, semantic or 0.0), signals
    if lexical >= 0.35:
        return Relation.POSSIBLY_RELATED, lexical, signals
    if semantic is not None and semantic >= SEMANTIC_RELATION_THRESHOLD:
        signals["semantic_rescue"] = True
        return Relation.POSSIBLY_RELATED, semantic, signals
    return Relation.NO_CLEAR_RELATION, max(lexical, semantic or 0.0), signals


def _relation_reason(relation: Relation, score: float, signals: dict[str, object]) -> str:
    lexical = signals.get("lexical_similarity")
    semantic = signals.get("semantic_similarity")
    if signals.get("semantic_rescue"):
        return f"语义检索发现可能相关（语义相似度 {semantic:.0%}，词面相似度 {lexical:.0%}）"
    if semantic is not None:
        return f"词面相似度 {lexical:.0%}，语义相似度 {semantic:.0%}"
    return f"标题、错误信息及运行条件综合相似度 {score:.0%}"


def _number_from_evidence(item: Evidence) -> int:
    match = re.search(r"(?:issue-|/issues/)(\d+)", f"{item.id} {item.url}")
    return int(match.group(1)) if match else 0


def _reproduction_steps(body: str) -> list[str]:
    lines = [line.strip() for line in body.splitlines()]
    steps = [re.sub(r"^\s*\d+[.)]\s*", "", line) for line in lines if re.match(r"^\s*\d+[.)]\s+", line)]
    if steps:
        return steps
    match = re.search(r"(?:steps to reproduce|steps|复现步骤)\s*[:：]\s*(.+)", body, re.IGNORECASE)
    return [match.group(1).strip()] if match else []


def _extract_after(body: str, labels: tuple[str, ...]) -> str | None:
    label_pattern = "|".join(re.escape(label) for label in labels)
    match = re.search(rf"(?:{label_pattern})\s*[:：]\s*([^\n]+)", body, re.IGNORECASE)
    return match.group(1).strip() if match else None


def _reply(issue: Issue, category: str, route: Route, missing: list[str], related: list[RelatedIssue], evidence: list[Evidence]) -> str:
    if route is Route.DECLINE:
        return "感谢反馈。根据当前范围与证据，本问题暂不进入开发；如影响范围或维护目标变化，可重新评估。"
    if route is Route.NEEDS_INFO:
        return f"感谢反馈。为了进一步定位问题，请补充：{'、'.join(missing) if missing else '更完整的使用背景和预期结果'}。补充后我们会继续确认是否需要进入开发处理。"
    if route is Route.DUPLICATE_REVIEW:
        candidate = related[0]
        wording = "可能与" if candidate.relation is Relation.POSSIBLY_RELATED else "与"
        return f"感谢反馈。当前问题{wording} #{candidate.number} 相关，请先核对关联Issue中的版本、触发条件和处理进展；如场景不同，请补充差异信息。"
    if route is Route.DOCS_HELP:
        source = evidence[0].title if evidence else "项目文档"
        return f"感谢提问。根据《{source}》中的说明，建议先按引用步骤进行配置；如仍未解决，请补充当前版本、配置和报错信息。"
    return "感谢提交完整的问题信息。当前未发现明确重复记录，已整理复现步骤、影响环境和验收条件，可进入代码定位与修复阶段。"


def analyze_issue(issue: Issue, evidence: list[Evidence], tool_calls: int = 0, elapsed_ms: int = 0, semantic_relation_enabled: bool = True) -> AnalysisResult:
    category = classify_issue(issue)
    missing = missing_information(issue, category)
    related: list[RelatedIssue] = []
    possibly: list[RelatedCandidate] = []
    for item in evidence:
        if item.kind != "issue":
            continue
        relation, score, signals = _relation(issue, item, semantic_relation_enabled=semantic_relation_enabled)
        if relation is Relation.NO_CLEAR_RELATION:
            continue
        number = _number_from_evidence(item)
        lexical = signals["lexical_similarity"] if isinstance(signals["lexical_similarity"], float) else None
        semantic = signals["semantic_similarity"] if isinstance(signals["semantic_similarity"], float) else None
        method = signals["retrieval_method"] if isinstance(signals["retrieval_method"], str) else None
        if relation is Relation.CONFIRMED_DUPLICATE:
            related.append(RelatedIssue(
                number=number, title=item.title, url=item.url, relation=relation,
                reason=_relation_reason(relation, score, signals), evidence_id=item.id,
                lexical_similarity=lexical, semantic_similarity=semantic,
                semantic_rescue=bool(signals["semantic_rescue"]), retrieval_method=method,
            ))
        else:
            possibly.append(RelatedCandidate(
                issue_number=number, title=item.title, url=item.url, relation=relation,
                relation_score=score, lexical_similarity=lexical, semantic_similarity=semantic,
                retrieval_method=method, semantic_rescue=bool(signals["semantic_rescue"]),
                evidence_id=item.id, reason=_relation_reason(relation, score, signals),
                requires_human_review=True, verified_duplicate=item.verified_duplicate,
            ))
    related.sort(key=lambda item: item.relation is not Relation.CONFIRMED_DUPLICATE)
    possibly.sort(key=lambda item: (-int(item.semantic_rescue), -(item.relation_score or 0.0)))

    docs = [item for item in evidence if item.kind == "document"]
    if category == "bug" and missing:
        route = Route.NEEDS_INFO
    elif related:
        route = Route.DUPLICATE_REVIEW
    elif category in {"question", "documentation"} and docs:
        route = Route.DOCS_HELP
    elif category == "bug" and not missing:
        route = Route.READY_FOR_CODING
    else:
        route = Route.NEEDS_INFO

    cited = []
    if route is Route.DOCS_HELP:
        cited = [item.id for item in docs[:3]]
    elif route is Route.DUPLICATE_REVIEW:
        cited = [item.evidence_id for item in related[:3]]
    cited.extend(item.evidence_id for item in possibly[:5])

    # V3: possibly_related is a side candidate, never a route decision by itself.
    secondary_actions: list[str] = []
    human_review_reasons: list[str] = []
    needs_human_review = False
    if possibly:
        secondary_actions.append("review_related_issue")
        needs_human_review = True
        human_review_reasons.append("semantic_related_candidate")
        if any(item.semantic_rescue for item in possibly):
            human_review_reasons.append("low_lexical_high_semantic")
    if route is Route.NEEDS_INFO:
        secondary_actions.append("request_more_info")

    packet = None
    if route is Route.READY_FOR_CODING:
        packet = CodingPacket(
            summary=issue.title,
            affected_version=_version(issue.body),
            environment=_extract_after(issue.body, ("OS", "Environment", "环境", "操作系统")),
            reproduction_steps=_reproduction_steps(issue.body),
            expected_behavior=_extract_after(issue.body, ("Expected", "预期行为", "预期")),
            actual_behavior=_extract_after(issue.body, ("Actual", "实际行为", "实际")),
            acceptance_criteria=["按照原复现步骤验证问题不再出现", "相关既有功能测试保持通过"],
            evidence_ids=[],
        )

    completeness = (5 - len(missing)) / 5 if category == "bug" else (0.75 if category != "unknown" else 0.35)
    supporting = [item for item in evidence if item.kind != "current_issue"]
    relevance = min(1.0, 0.25 + 0.18 * len(supporting))
    breakdown = calculate_confidence(
        0.85 if category != "unknown" else 0.4,
        completeness,
        relevance,
        0.35 if packet else 0.15,
        0.9 if route in {Route.READY_FOR_CODING, Route.DOCS_HELP, Route.DUPLICATE_REVIEW} else 0.65,
    )
    confidence = breakdown.total
    conclusion = {
        Route.DOCS_HELP: "当前问题可优先通过项目文档处理。",
        Route.NEEDS_INFO: "现有信息不足以安全进入代码修改阶段。",
        Route.DUPLICATE_REVIEW: "发现需要维护者核对的历史关联Issue。",
        Route.READY_FOR_CODING: "问题信息完整且未发现明确重复，可转交Coding Agent。",
        Route.DECLINE: "当前问题不符合项目维护范围，暂不进入开发。",
    }[route]
    next_action = {
        Route.DOCS_HELP: "核对引用文档并回复提交者",
        Route.NEEDS_INFO: "请求提交者补充关键信息",
        Route.DUPLICATE_REVIEW: "核对关联Issue的版本与触发条件",
        Route.READY_FOR_CODING: "审核任务包后转交Coding Agent",
        Route.DECLINE: "记录不处理原因并由维护者确认",
    }[route]
    return AnalysisResult(issue=issue, category=category, route=route, confidence=confidence, missing_information=missing, related_issues=related[:3], possibly_related=possibly[:5], evidence=evidence, citation_ids=cited, conclusion=conclusion, next_action=next_action, reply_draft=_reply(issue, category, route, missing, related, evidence), coding_packet=packet, tool_calls=tool_calls, elapsed_ms=elapsed_ms, confidence_breakdown=breakdown, needs_human_review=needs_human_review, human_review_reasons=human_review_reasons, secondary_actions=secondary_actions)
