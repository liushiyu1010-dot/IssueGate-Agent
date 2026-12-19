from __future__ import annotations

import re

from issuegate.clues import TechnicalClues
from issuegate.domain import Evidence

# Minimum similarity for a document/issue evidence to count as "relevant" during
# deterministic evidence evaluation. Kept as module constants so the thresholds
# are visible and tunable in one place.
DOC_SIM_THRESHOLD = 0.5
ISSUE_SIM_THRESHOLD = 0.35
CODE_SIM_THRESHOLD = 0.35

_REQUIRED_BY_CATEGORY: dict[str, set[str]] = {
    "question": {"document"},
    "documentation": {"document"},
    "bug": {"code", "issue"},
    "performance": {"code", "issue"},
    "test_flake": {"code", "issue"},
    "feature": {"issue", "document"},
    "unknown": {"document", "issue", "code"},
}

_CN_EN_SYNONYMS = {
    "崩溃": "crash",
    "报错": "error",
    "异常": "exception",
    "超时": "timeout",
    "导出": "export",
    "导入": "import",
    "性能": "performance",
    "延迟": "latency",
    "失败": "failure",
}

_TOKEN_RE = re.compile(r"[a-zA-Z_][\w.]*|[一-鿿]{2,}")


def required_evidence_types(category: str) -> set[str]:
    return _REQUIRED_BY_CATEGORY.get(category, {"document", "issue", "code"})


def _doc_satisfied(evidence: list[Evidence]) -> tuple[bool, str]:
    docs = [item for item in evidence if item.kind == "document"]
    if not docs:
        return False, "no document evidence"
    best = max(docs, key=lambda item: item.similarity_score or 0.0)
    score = best.similarity_score or 0.0
    if score >= DOC_SIM_THRESHOLD:
        return True, f"document {best.id} similarity {score:.2f}"
    return False, f"best document similarity {score:.2f} below {DOC_SIM_THRESHOLD}"


def _code_satisfied(evidence: list[Evidence], clues: TechnicalClues) -> tuple[bool, str]:
    codes = [item for item in evidence if item.kind == "code"]
    if not codes:
        return False, "no code evidence"
    clue_paths = {path.lower() for path in clues.paths}
    clue_symbols = {symbol.lower().lstrip("self.").lstrip("this.") for symbol in clues.symbols}
    for item in codes:
        path = (item.path or "").lower()
        if clue_paths and any(needle in path or path in needle for needle in clue_paths):
            return True, f"code {item.id} path matches clues"
        symbol = (item.symbol or "").lower()
        if clue_symbols and any(needle in symbol for needle in clue_symbols):
            return True, f"code {item.id} symbol matches clues"
        text = (item.excerpt or "").lower()
        if clue_symbols and any(needle in text for needle in clue_symbols):
            return True, f"code {item.id} excerpt contains clue symbol"
        if (item.similarity_score or 0.0) >= CODE_SIM_THRESHOLD:
            return True, f"code {item.id} semantic similarity {item.similarity_score:.2f}"
    return False, "code evidence present but no path/symbol/semantic hit"


def _issue_satisfied(evidence: list[Evidence]) -> tuple[bool, str]:
    issues = [item for item in evidence if item.kind == "issue"]
    if not issues:
        return False, "no issue evidence"
    best = max(issues, key=lambda item: item.similarity_score or 0.0)
    score = best.similarity_score or 0.0
    if score >= ISSUE_SIM_THRESHOLD:
        return True, f"issue {best.id} similarity {score:.2f}"
    return False, f"best issue similarity {score:.2f} below {ISSUE_SIM_THRESHOLD}"


def evaluate_evidence(
    *,
    category: str,
    clues: TechnicalClues,
    evidence: list[Evidence],
    replan_count: int,
    tool_calls: int,
    elapsed_ms: int,
    max_elapsed_ms: int,
    max_replans: int = 2,
    max_tool_calls: int = 6,
) -> dict[str, object]:
    """Deterministic, explainable evidence-sufficiency check (no LLM judge)."""
    required = required_evidence_types(category)
    checks: dict[str, bool] = {}
    reasons: list[str] = []
    for rtype in ("code", "issue", "document"):
        if rtype not in required:
            continue
        if rtype == "code":
            ok, reason = _code_satisfied(evidence, clues)
        elif rtype == "issue":
            ok, reason = _issue_satisfied(evidence)
        else:
            ok, reason = _doc_satisfied(evidence)
        checks[rtype] = ok
        reasons.append(f"{rtype}:{'ok' if ok else 'missing'} ({reason})")

    sufficient = any(checks.values())
    # V5: coding is a strictly stronger bar than resolution. You can answer a
    # question or request more info without code, but you cannot produce a
    # grounded implementation plan without code evidence that matches the issue.
    sufficient_for_coding = checks.get("code", False)
    missing = [rtype for rtype in ("code", "issue", "document") if rtype in checks and not checks[rtype]]
    if sufficient:
        stop_reason = "sufficient_evidence"
    elif replan_count >= max_replans:
        stop_reason = "replan_limit"
    elif tool_calls >= max_tool_calls:
        stop_reason = "budget_exhausted"
    elif elapsed_ms >= max_elapsed_ms - 2000:
        stop_reason = "timeout"
    else:
        stop_reason = None

    if sufficient_for_coding:
        recommended_next_action = "prepare_implementation_plan"
    elif sufficient:
        if checks.get("document"):
            recommended_next_action = "answer_from_docs"
        elif checks.get("issue"):
            recommended_next_action = "review_related_issue"
        else:
            recommended_next_action = None
    else:
        recommended_next_action = "retrieve_more" if stop_reason is None else "request_more_info"

    return {
        "sufficient": sufficient,
        "sufficient_for_resolution": sufficient,
        "sufficient_for_coding": sufficient_for_coding,
        "missing_evidence": missing,
        "supporting_evidence_ids": [item.id for item in evidence if item.kind in checks and checks[item.kind]],
        "recommended_next_action": recommended_next_action,
        "stop_reason": stop_reason,
        "should_continue": stop_reason is None,
        "required": sorted(required),
        "checks": checks,
        "reason": "; ".join(reasons),
    }


_CODING_CATEGORIES = {"bug", "performance", "feature", "test_flake"}


def _next_action_for(missing: list[str], category: str) -> str:
    if "code" in missing and category in _CODING_CATEGORIES:
        return "inspect_code"
    return "retrieve_more"


def decide_next(
    *,
    assessment: dict[str, object],
    category: str,
    replan_count: int,
    tool_calls: int,
    max_replans: int = 2,
    max_tool_calls: int = 6,
    llm_calls: int = 0,
    max_llm_calls: int = 4,
    retrieved_chunks: int = 0,
    max_retrieved_chunks: int = 40,
) -> "AgentDecision":
    """Deterministic STOP / CONTINUE decision from an evidence assessment.

    V5.2 replaces the implicit "stop_reason is None" loop control: the agent now
    states why it stops or continues and what it will do next. max_replans /
    max_tool_calls / max_llm_calls / max_retrieved_chunks remain only as hard
    safety ceilings, not the primary signal.
    """
    from issuegate.domain import AgentDecision

    stop_reason = assessment["stop_reason"]
    missing = list(assessment["missing_evidence"])
    supporting = list(assessment["supporting_evidence_ids"])
    sufficient_for_coding = bool(assessment["sufficient_for_coding"])
    budget_state = {
        "tool_calls_used": tool_calls,
        "replans_used": replan_count,
        "llm_calls_used": llm_calls,
        "retrieved_chunks_used": retrieved_chunks,
        "tool_calls_remaining": max(0, max_tool_calls - tool_calls),
        "replans_remaining": max(0, max_replans - replan_count),
        "llm_calls_remaining": max(0, max_llm_calls - llm_calls),
        "retrieved_chunks_remaining": max(0, max_retrieved_chunks - retrieved_chunks),
    }

    if stop_reason is None:
        next_action = _next_action_for(missing, category)
        return AgentDecision(
            decision="continue",
            reason=f"证据不足（缺 {'、'.join(missing) or '证据'}），继续检索",
            next_action=next_action,
            missing_evidence=missing,
            supporting_evidence_ids=supporting,
            budget_state=budget_state,
        )

    if sufficient_for_coding:
        final_action, reason = "ready_for_coding", "code evidence sufficient for implementation"
    elif assessment["recommended_next_action"] == "answer_from_docs":
        final_action, reason = "docs_help", "documentation evidence answers the issue"
    elif assessment["recommended_next_action"] == "review_related_issue":
        final_action, reason = "duplicate_review", "related issue candidate requires review"
    else:
        final_action = "needs_info"
        if stop_reason in {"replan_limit", "budget_exhausted", "timeout"}:
            reason = f"{stop_reason}：证据不足前已停止"
        else:
            reason = "evidence insufficient to resolve"

    return AgentDecision(
        decision="stop",
        reason=reason,
        final_action=final_action,
        missing_evidence=missing,
        supporting_evidence_ids=supporting,
        budget_state=budget_state,
    )


def query_rewrite(
    prev_query: str,
    clues: TechnicalClues,
    category: str,
    query_history: list[str],
) -> str:
    """Deterministic, zero-cost query rewrite.

    Enriches the previous query with clue tokens (symbols/paths/exceptions/
    versions), adds a small CN->EN technical synonym set, and drops tokens that
    were already tried in query_history.
    """
    tokens = set(_TOKEN_RE.findall(prev_query.lower()))
    additions: list[str] = []
    for field in ("symbols", "paths", "exceptions", "versions"):
        for value in getattr(clues, field):
            for token in _TOKEN_RE.findall(value.lower()):
                if token not in tokens and token not in additions:
                    additions.append(token)
    for cn, en in _CN_EN_SYNONYMS.items():
        if cn in prev_query and en not in tokens and en not in additions:
            additions.append(en)

    tried: set[str] = set()
    for history in query_history:
        tried.update(_TOKEN_RE.findall(history.lower()))
    additions = [token for token in additions if token not in tried]

    if not additions:
        return prev_query
    return f"{prev_query} {' '.join(additions[:6])}".strip()
