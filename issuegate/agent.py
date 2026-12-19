from __future__ import annotations

import asyncio
import re
import time
from typing import Any, Protocol, TypedDict

from langgraph.graph import END, START, StateGraph

from issuegate.agentic import decide_next, evaluate_evidence, query_rewrite
from issuegate.clues import TechnicalClues, extract_clues, merge_clues
from issuegate.confidence import calculate_confidence
from issuegate.deepseek import RetrievalPlan, SynthesisDraft
from issuegate.domain import AnalysisMode, AnalysisResult, AgentDecision, Evidence, Issue, Route
from issuegate.guardrails import human_review_reasons, validate_grounding
from issuegate.heuristics import analyze_issue, classify_issue

class AgentTools(Protocol):
    async def fetch_issue(self, url: str) -> Issue: ...
    async def search_docs(self, issue: Issue, query: str, methods: tuple[str, ...] = ("hybrid",)) -> list[Evidence]: ...
    async def search_issues(self, issue: Issue, query: str, methods: tuple[str, ...] = ("hybrid",)) -> list[Evidence]: ...


class AgentTimeoutError(RuntimeError):
    """The complete analysis exceeded its execution budget."""


class AgentState(TypedDict, total=False):
    issue_url: str
    issue: Issue
    category: str
    evidence: list[Evidence]
    tool_calls: int
    warnings: list[str]
    result: AnalysisResult
    started_at: float
    clues: TechnicalClues
    retrieval_plan: RetrievalPlan
    tool_records: list[dict[str, object]]
    model_latency_ms: int
    model_plan_ms: int
    synthesis_draft: SynthesisDraft
    replan_count: int
    query_history: list[str]
    stop_reason: str | None
    sufficient_for_coding: bool
    agent_decision: AgentDecision
    llm_calls: int
    eval_trace: list[dict[str, object]]
    retrieval_methods_used: list[str]
    semantic_query_count: int
    vector_hit_count: int
    embedding_provider: str | None
    semantic_embedding_ms: int
    vector_search_ms: int
    semantic_query_cache_hits: int
    needs_human_review: bool


def _normalize_query(query: str) -> str:
    return " ".join(query.lower().split())


def _semantic_seed_query(issue: Issue, max_chars: int = 2400) -> str:
    """Keep the semantic seed representative without encoding unbounded issue bodies."""
    title = " ".join(issue.title.split())[:512]
    body = issue.body.strip()
    available = max(0, max_chars - len(title) - 1)
    if len(body) > available:
        marker = "\n[… issue body omitted …]\n"
        content_budget = max(0, available - len(marker))
        tail_size = min(600, content_budget // 3)
        head_size = max(0, content_budget - tail_size)
        body = body[:head_size] + marker + (body[-tail_size:] if tail_size else "")
    return f"{title}\n{body}"[:max_chars].strip()


def _replan_tool(category: str) -> str:
    if category in {"question", "documentation"}:
        return "docs"
    if category == "feature":
        return "history"
    return "code"


class IssueGateAgent:
    def __init__(self, tools: AgentTools, max_tool_calls: int = 6, max_elapsed_seconds: float | None = None, enhancer: Any | None = None, deepseek: Any | None = None, max_replans: int = 2, max_llm_calls: int = 4, max_retrieved_chunks: int = 40, require_semantic: bool = False, stage_callback: Any | None = None):
        self.tools = tools
        self.max_tool_calls = max_tool_calls
        self.max_elapsed_seconds = max_elapsed_seconds if max_elapsed_seconds is not None else (360.0 if deepseek or enhancer else 45.0)
        self.enhancer = enhancer
        self.deepseek = deepseek
        # V5.3 budget: explicit caps (hard safety limits) plus the usage counters
        # tracked in AgentState. max_replans/max_llm_calls/max_retrieved_chunks
        # are new; max_tool_calls predates V5.
        self.max_replans = max_replans
        self.max_llm_calls = max_llm_calls
        self.max_retrieved_chunks = max_retrieved_chunks
        self.require_semantic = require_semantic
        self.stage_callback = stage_callback
        self.graph = self._build_graph()

    def _set_stage(self, stage: str) -> None:
        if self.stage_callback is not None:
            self.stage_callback(stage)

    def _budget_state(self, state: AgentState) -> dict[str, int]:
        used = state.get("llm_calls", 0)
        return {
            "tool_calls_used": state.get("tool_calls", 0),
            "replans_used": state.get("replan_count", 0),
            "llm_calls_used": used,
            "retrieved_chunks_used": len(state.get("evidence", [])),
            "tool_calls_remaining": max(0, self.max_tool_calls - state.get("tool_calls", 0)),
            "replans_remaining": max(0, self.max_replans - state.get("replan_count", 0)),
            "llm_calls_remaining": max(0, self.max_llm_calls - used),
            "retrieved_chunks_remaining": max(0, self.max_retrieved_chunks - len(state.get("evidence", []))),
        }

    def _build_graph(self):
        graph = StateGraph(AgentState)
        graph.add_node("fetch", self._fetch)
        graph.add_node("inspect", self._inspect)
        graph.add_node("model_plan", self._model_plan)
        graph.add_node("retrieve", self._retrieve)
        graph.add_node("evidence_evaluate", self._evidence_evaluate)
        graph.add_node("replan", self._replan)
        graph.add_node("deep_synthesize", self._deep_synthesize)
        graph.add_node("guardrail", self._guardrail)
        graph.add_node("human_review", self._human_review)
        graph.add_node("search_docs", self._search_docs)
        graph.add_node("search_issues", self._search_issues)
        graph.add_node("synthesize", self._synthesize)
        graph.add_edge(START, "fetch")
        graph.add_edge("fetch", "inspect")
        graph.add_conditional_edges("inspect", self._select_search, {"model": "model_plan", "docs": "search_docs", "issues": "search_issues", "finish": "synthesize"})
        graph.add_conditional_edges("model_plan", self._after_plan, {"retrieve": "retrieve", "synthesize": "deep_synthesize"})
        graph.add_edge("retrieve", "evidence_evaluate")
        graph.add_conditional_edges("evidence_evaluate", self._after_evaluate, {"replan": "replan", "synthesize": "deep_synthesize"})
        graph.add_edge("replan", "retrieve")
        graph.add_edge("deep_synthesize", "guardrail")
        graph.add_edge("guardrail", "human_review")
        graph.add_edge("human_review", END)
        graph.add_edge("search_docs", "synthesize")
        graph.add_edge("search_issues", "synthesize")
        graph.add_edge("synthesize", END)
        return graph.compile()

    def _can_call(self, state: AgentState) -> bool:
        return state.get("tool_calls", 0) < self.max_tool_calls

    async def _fetch(self, state: AgentState) -> dict[str, Any]:
        if not self._can_call(state):
            raise RuntimeError("工具调用预算不足，无法读取Issue")
        self._set_stage("fetching_issue")
        started = time.perf_counter()
        issue = await self.tools.fetch_issue(state["issue_url"])
        duration_ms = int((time.perf_counter() - started) * 1000)
        current = Evidence(id=f"current-{issue.number}", kind="current_issue", repository=issue.repository, title=issue.title, excerpt=issue.body[:8000] or issue.title, url=issue.url, created_at=issue.created_at)
        evidence = [current]
        records: list[dict[str, object]] = [{"tool": "fetch_issue", "query": state["issue_url"], "result_ids": [current.id], "retrieval_method": "direct", "duration_ms": duration_ms}]
        methods_used: list[str] = []
        retriever = getattr(self.tools, "retriever", None)
        if self.require_semantic:
            embedder = getattr(retriever, "embedder", None)
            if (
                retriever is None
                or getattr(embedder, "name", None) != "bge-m3"
                or not bool(getattr(embedder, "is_ready", False))
                or not bool(getattr(retriever, "semantic_enabled", False))
            ):
                raise RuntimeError("BGE-M3 未就绪，在线分析已停止")
            self._set_stage("semantic_query")
            semantic_started = time.perf_counter()
            semantic_query = _semantic_seed_query(issue)
            seed_evidence = await retriever.search(
                issue=issue, query=semantic_query, methods=("vector",), k=5
            )
            evidence = list({item.id: item for item in [*evidence, *seed_evidence]}.values())
            methods_used.append("vector")
            records.append({
                "tool": "semantic_seed",
                "query": semantic_query[:500] or issue.title,
                "query_char_count": len(semantic_query),
                "result_ids": [item.id for item in seed_evidence],
                "retrieval_method": "vector",
                "duration_ms": int((time.perf_counter() - semantic_started) * 1000),
                "semantic_query_count": getattr(retriever, "semantic_query_count", 0),
                "vector_hit_count": getattr(retriever, "vector_hit_count", 0),
                "embedding_ms": getattr(retriever, "semantic_embedding_ms", 0),
                "vector_search_ms": getattr(retriever, "vector_search_ms", 0),
                "query_cache_hits": getattr(retriever, "semantic_query_cache_hits", 0),
            })
        return {
            "issue": issue,
            "tool_calls": state.get("tool_calls", 0) + 1,
            "evidence": evidence,
            "warnings": [],
            "tool_records": records,
            "retrieval_methods_used": methods_used,
            "semantic_query_count": getattr(retriever, "semantic_query_count", 0),
            "vector_hit_count": getattr(retriever, "vector_hit_count", 0),
            "embedding_provider": getattr(getattr(retriever, "embedder", None), "name", None),
            "semantic_embedding_ms": getattr(retriever, "semantic_embedding_ms", 0),
            "vector_search_ms": getattr(retriever, "vector_search_ms", 0),
            "semantic_query_cache_hits": getattr(retriever, "semantic_query_cache_hits", 0),
        }

    async def _inspect(self, state: AgentState) -> dict[str, Any]:
        category = classify_issue(state["issue"])
        return {"category": category, "clues": extract_clues(state["issue"].title, state["issue"].body, category)}

    def _select_search(self, state: AgentState) -> str:
        if self.deepseek:
            return "model"
        if not self._can_call(state):
            return "finish"
        if state["category"] in {"question", "documentation", "unknown"}:
            return "docs"
        if state["category"] in {"bug", "feature"}:
            return "issues"
        return "finish"

    async def _model_plan(self, state: AgentState) -> dict[str, Any]:
        self._set_stage("deepseek_planning")
        started = time.perf_counter()
        plan = await self.deepseek.plan_retrieval(state["issue"], state["clues"])
        merged = merge_clues(state["clues"], plan.clues)
        duration_ms = int((time.perf_counter() - started) * 1000)
        return {"retrieval_plan": plan, "clues": merged, "category": plan.category, "model_latency_ms": duration_ms, "model_plan_ms": duration_ms, "llm_calls": state.get("llm_calls", 0) + 1}

    def _after_plan(self, state: AgentState) -> str:
        plan = state.get("retrieval_plan")
        if plan is not None and not plan.needs_retrieval:
            return "synthesize"
        return "retrieve"

    async def _retrieve(self, state: AgentState) -> dict[str, Any]:
        self._set_stage("retrieval")
        evidence = list(state.get("evidence", []))
        calls = state.get("tool_calls", 0)
        records = list(state.get("tool_records", []))
        methods_used = list(state.get("retrieval_methods_used", []))
        plan = state["retrieval_plan"]
        seen: set[tuple[str, str]] = set()
        for index, tool in enumerate(plan.requested_tools):
            if calls >= self.max_tool_calls or time.perf_counter() - state["started_at"] >= self.max_elapsed_seconds - 2:
                break
            query = plan.queries[index] if index < len(plan.queries) else state["issue"].title
            method = plan.retrieval_methods[index] if index < len(plan.retrieval_methods) else "hybrid"
            key = (tool, _normalize_query(query))
            if key in seen:
                continue
            seen.add(key)
            found: list[Evidence] = []
            tool_started = time.perf_counter()
            methods = (method,) if method else ("hybrid",)
            if tool == "history":
                found = await self.tools.search_issues(state["issue"], query, methods=methods)
            elif tool == "docs":
                found = await self.tools.search_docs(state["issue"], query, methods=methods)
            elif tool == "discussion" and hasattr(self.tools, "search_discussion"):
                found = await self.tools.search_discussion(state["issue"])
            elif tool == "code" and hasattr(self.tools, "search_code"):
                found = await self.tools.search_code(state["issue"], state["clues"], query, methods=methods)
            else:
                continue
            calls += 1
            remaining_slots = self.max_retrieved_chunks - len(evidence)
            capped = found[: max(0, min(5, remaining_slots))]
            evidence.extend(capped)
            retriever = getattr(self.tools, "retriever", None)
            actual_method = (
                "direct_github_api"
                if tool in {"code", "discussion"}
                else getattr(retriever, "last_search_method", None) or method
            )
            if actual_method not in methods_used:
                methods_used.append(actual_method)
            records.append({"tool": tool, "query": query, "result_ids": [item.id for item in found[:5]], "retrieval_method": actual_method, "duration_ms": int((time.perf_counter() - tool_started) * 1000)})
        unique = {item.id: item for item in evidence}
        retriever = getattr(self.tools, "retriever", None)
        return {
            "evidence": list(unique.values()),
            "tool_calls": calls,
            "tool_records": records,
            "retrieval_methods_used": methods_used,
            "semantic_query_count": getattr(retriever, "semantic_query_count", state.get("semantic_query_count", 0)),
            "vector_hit_count": getattr(retriever, "vector_hit_count", state.get("vector_hit_count", 0)),
            "embedding_provider": getattr(getattr(retriever, "embedder", None), "name", state.get("embedding_provider")),
            "semantic_embedding_ms": getattr(retriever, "semantic_embedding_ms", state.get("semantic_embedding_ms", 0)),
            "vector_search_ms": getattr(retriever, "vector_search_ms", state.get("vector_search_ms", 0)),
            "semantic_query_cache_hits": getattr(retriever, "semantic_query_cache_hits", state.get("semantic_query_cache_hits", 0)),
        }

    async def _evidence_evaluate(self, state: AgentState) -> dict[str, Any]:
        elapsed_ms = int((time.perf_counter() - state["started_at"]) * 1000)
        verdict = evaluate_evidence(
            category=state["category"],
            clues=state["clues"],
            evidence=state.get("evidence", []),
            replan_count=state.get("replan_count", 0),
            tool_calls=state.get("tool_calls", 0),
            elapsed_ms=elapsed_ms,
            max_elapsed_ms=int(self.max_elapsed_seconds * 1000),
            max_replans=self.max_replans,
            max_tool_calls=self.max_tool_calls,
        )
        trace = list(state.get("eval_trace", []))
        decision = decide_next(
            assessment=verdict,
            category=state["category"],
            replan_count=state.get("replan_count", 0),
            tool_calls=state.get("tool_calls", 0),
            max_replans=self.max_replans,
            max_tool_calls=self.max_tool_calls,
            llm_calls=state.get("llm_calls", 0),
            max_llm_calls=self.max_llm_calls,
            retrieved_chunks=len(state.get("evidence", [])),
            max_retrieved_chunks=self.max_retrieved_chunks,
        )
        trace.append({
            "round": state.get("replan_count", 0),
            "elapsed_ms": elapsed_ms,
            **verdict,
            "agent_decision": decision.model_dump(mode="json"),
        })
        return {
            "stop_reason": verdict["stop_reason"],
            "sufficient_for_coding": verdict["sufficient_for_coding"],
            "agent_decision": decision,
            "eval_trace": trace,
        }

    def _after_evaluate(self, state: AgentState) -> str:
        decision = state.get("agent_decision")
        if decision is not None:
            return "synthesize" if decision.decision == "stop" else "replan"
        return "synthesize" if state.get("stop_reason") else "replan"

    async def _replan(self, state: AgentState) -> dict[str, Any]:
        replan_count = state.get("replan_count", 0) + 1
        query_history = list(state.get("query_history", []))
        plan = state["retrieval_plan"]
        prev_query = plan.queries[-1] if plan.queries else state["issue"].title
        new_query = query_rewrite(prev_query, state["clues"], state["category"], query_history)
        query_history.append(_normalize_query(new_query))
        decision = state.get("agent_decision")
        missing = decision.missing_evidence if decision is not None else []
        tool = _replan_tool(state["category"])
        # V5.2: target the tool toward the evidence gap instead of a fixed
        # category mapping, so replans actually chase the missing evidence.
        if decision is not None and decision.next_action == "inspect_code":
            tool = "code"
        elif "document" in missing:
            tool = "docs"
        elif "code" in missing:
            tool = "code"
        elif "issue" in missing:
            tool = "history"
        new_plan = RetrievalPlan(
            category=plan.category,
            clues=plan.clues,
            evidence_gaps=plan.evidence_gaps,
            requested_tools=[tool],
            queries=[new_query],
            retrieval_methods=["hybrid"],
            needs_retrieval=True,
        )
        records = list(state.get("tool_records", []))
        records.append({"tool": "replan", "query": new_query, "result_ids": [], "retrieval_method": "hybrid", "replan_count": replan_count})
        return {"retrieval_plan": new_plan, "replan_count": replan_count, "query_history": query_history, "tool_records": records}

    async def _deep_synthesize(self, state: AgentState) -> dict[str, Any]:
        self._set_stage("deepseek_synthesis")
        started = time.perf_counter()
        draft = await self.deepseek.synthesize(state["issue"], state["evidence"], state.get("tool_records", []))
        synthesis_ms = int((time.perf_counter() - started) * 1000)
        model_ms = state.get("model_latency_ms", 0) + synthesis_ms
        return {"synthesis_draft": draft, "model_latency_ms": model_ms, "llm_calls": state.get("llm_calls", 0) + 1}

    async def _guardrail(self, state: AgentState) -> dict[str, Any]:
        draft = state["synthesis_draft"]
        base = analyze_issue(state["issue"], state["evidence"], state.get("tool_calls", 0), 0)
        duplicate_without_verified_signal = (
            draft.decision.disposition == "duplicate_review"
            and not any(item.relation.value == "confirmed_duplicate" for item in base.related_issues)
        )
        if duplicate_without_verified_signal:
            draft.decision.disposition = base.route.value
        grounded = validate_grounding(
            draft.decision, draft.maintenance_plan, state["issue"], state["evidence"],
            sufficient_for_coding=state.get("sufficient_for_coding", False),
        )
        decision = grounded.decision
        plan = grounded.maintenance_plan
        warnings = grounded.warnings
        if duplicate_without_verified_signal:
            warnings.append("模型重复判断缺少 verified signal，已按确定性主路由重新评估")
        known = {item.id for item in state["evidence"]}
        code_by_id = {item.id: item for item in state["evidence"] if item.kind == "code"}
        route = Route(decision.disposition)
        if warnings:
            decision.summary = "当前证据尚未通过核验，暂不能确认原处理建议。"
            decision.maintainer_actions = ["维护者继续定位并核验相关源码或文档，再决定是否进入开发"]
            draft.reply_draft = "感谢提供问题报告。当前检索证据不足以确认处理方案，建议维护者先核验相关实现与复现结果，再决定后续处理。"
            # V5: keep the evidence chain intact on downgrade. The rationale that
            # survived grounding is still valid; only the disposition changes.
        rule_category = classify_issue(state["issue"])
        has_code = bool(plan and plan.affected_code)
        verified_symbol = bool(plan and any(
            item.symbol and re.search(r"\b(?:def|class)\s+" + re.escape(item.symbol.split(".")[-1]) + r"\b", code_by_id[item.evidence_id].excerpt)
            for item in plan.affected_code
        ))
        breakdown = calculate_confidence(
            1.0 if rule_category == decision.category else 0.65,
            {"sufficient": 1.0, "partial": 0.65, "insufficient": 0.3}[decision.evidence_sufficiency],
            self._evidence_coverage(state["issue"], state["evidence"], decision.rationale),
            (1.0 if verified_symbol else 0.5) if has_code else 0.0,
            1.0 if not warnings else 0.5,
        )
        citation_ids = []
        for statement in decision.rationale:
            citation_ids.extend(statement.evidence_ids)
        if plan:
            for hypothesis in plan.root_cause_hypotheses:
                citation_ids.extend(hypothesis.evidence_ids)
            citation_ids.extend(item.evidence_id for item in plan.affected_code)
        secondary_actions: list[str] = []
        if base.possibly_related:
            secondary_actions.append("review_related_issue")
        if route is Route.NEEDS_INFO:
            secondary_actions.append("request_more_info")
        result = AnalysisResult(
            issue=state["issue"], category=decision.category, route=route, confidence=breakdown.total,
            missing_information=decision.evidence_gaps, related_issues=base.related_issues,
            possibly_related=base.possibly_related, secondary_actions=secondary_actions,
            evidence=state["evidence"], citation_ids=list(dict.fromkeys(identifier for identifier in citation_ids if identifier in known)),
            conclusion=decision.summary, next_action=decision.maintainer_actions[0] if decision.maintainer_actions else "维护者复核决策卡",
            reply_draft=draft.reply_draft, tool_calls=state.get("tool_calls", 0),
            elapsed_ms=max(0, int((time.perf_counter() - state["started_at"]) * 1000)), analysis_mode=AnalysisMode.DEEPSEEK,
            model_used=getattr(self.deepseek, "model", None), model_latency_ms=state.get("model_latency_ms", 0), decision=decision,
            maintenance_plan=plan, confidence_breakdown=breakdown, warnings=warnings,
            tool_trace=state.get("tool_records", []),
            model_calls=list(getattr(self.deepseek, "call_records", [])),
            stop_reason=state.get("stop_reason"),
            eval_trace=state.get("eval_trace", []),
            retrieval_methods_used=state.get("retrieval_methods_used", []),
            semantic_query_count=state.get("semantic_query_count", 0),
            vector_hit_count=state.get("vector_hit_count", 0),
            embedding_provider=state.get("embedding_provider"),
            semantic_embedding_ms=state.get("semantic_embedding_ms", 0),
            vector_search_ms=state.get("vector_search_ms", 0),
            semantic_query_cache_hits=state.get("semantic_query_cache_hits", 0),
            replan_count=state.get("replan_count", 0),
            timing_breakdown_ms={"model_plan": state.get("model_plan_ms", 0), "retrieval": sum(int(item.get("duration_ms", 0)) for item in state.get("tool_records", [])[1:]), "semantic_embedding": state.get("semantic_embedding_ms", 0), "vector_search": state.get("vector_search_ms", 0), "model_synthesis": state.get("model_latency_ms", 0) - state.get("model_plan_ms", 0), "model_total": state.get("model_latency_ms", 0), "total": max(0, int((time.perf_counter() - state["started_at"]) * 1000))},
        )
        result.timing_breakdown_ms["total"] = result.elapsed_ms
        return {"result": result}

    async def _human_review(self, state: AgentState) -> dict[str, Any]:
        result = state["result"]
        reasons = human_review_reasons(result)
        if reasons:
            result.needs_human_review = True
            result.human_review_reasons = reasons
        return {"result": result, "needs_human_review": bool(reasons)}

    @staticmethod
    def _evidence_coverage(issue, evidence, rationale) -> float:
        """Lexical evidence coverage, not a probability of factual correctness."""
        by_id = {item.id: item for item in evidence}
        terms = IssueGateAgent._meaningful_terms(issue.text)
        scores = []
        for statement in rationale:
            score = 0.0
            for identifier in statement.evidence_ids:
                item = by_id.get(identifier)
                if not item:
                    continue
                if item.kind == "current_issue":
                    score = max(score, 0.25)
                else:
                    overlap = terms & IssueGateAgent._meaningful_terms(item.excerpt)
                    score = max(score, min(0.75, len(overlap) / max(1, len(terms))))
            scores.append(score)
        return sum(scores) / len(scores) if scores else 0.0

    @staticmethod
    def _meaningful_terms(text: str) -> set[str]:
        stop = {"how", "do", "i", "the", "a", "to", "with", "need", "configure", "文档", "如何", "怎么"}
        return {term for term in re.findall(r"[a-z0-9_+-]{2,}|[一-鿿]{2,}", text.lower()) if term not in stop}

    async def _search_docs(self, state: AgentState) -> dict[str, Any]:
        if not self._can_call(state):
            return {"warnings": [*state.get("warnings", []), "已达到工具调用预算，跳过文档检索"]}
        started = time.perf_counter()
        found = await self.tools.search_docs(state["issue"], state["issue"].title)
        retriever = getattr(self.tools, "retriever", None)
        method = getattr(retriever, "last_search_method", None) or "hybrid"
        record = {"tool": "docs", "query": state["issue"].title, "result_ids": [item.id for item in found[:5]], "retrieval_method": method, "duration_ms": int((time.perf_counter() - started) * 1000)}
        return {"evidence": [*state.get("evidence", []), *found[:5]], "tool_calls": state.get("tool_calls", 0) + 1, "tool_records": [*state.get("tool_records", []), record]}

    async def _search_issues(self, state: AgentState) -> dict[str, Any]:
        if not self._can_call(state):
            return {"warnings": [*state.get("warnings", []), "已达到工具调用预算，跳过历史Issue检索"]}
        started = time.perf_counter()
        found = await self.tools.search_issues(state["issue"], state["issue"].title)
        retriever = getattr(self.tools, "retriever", None)
        method = getattr(retriever, "last_search_method", None) or "hybrid"
        record = {"tool": "history", "query": state["issue"].title, "result_ids": [item.id for item in found[:5]], "retrieval_method": method, "duration_ms": int((time.perf_counter() - started) * 1000)}
        return {"evidence": [*state.get("evidence", []), *found[:5]], "tool_calls": state.get("tool_calls", 0) + 1, "tool_records": [*state.get("tool_records", []), record]}

    async def _synthesize(self, state: AgentState) -> dict[str, Any]:
        warnings = list(state.get("warnings", []))
        if state.get("tool_calls", 0) >= self.max_tool_calls and not [item for item in state.get("evidence", []) if item.kind != "current_issue"]:
            warnings.append("已达到工具调用预算，结果仅基于当前Issue")
        elapsed_ms = max(0, int((time.perf_counter() - state["started_at"]) * 1000))
        result = analyze_issue(state["issue"], state.get("evidence", []), state.get("tool_calls", 0), elapsed_ms)
        result.warnings.extend(warnings)
        if self.enhancer:
            result = await self.enhancer.enhance(result)
        result.elapsed_ms = max(0, int((time.perf_counter() - state["started_at"]) * 1000))
        result.tool_trace = state.get("tool_records", [])
        result.timing_breakdown_ms = {"retrieval": sum(int(item.get("duration_ms", 0)) for item in result.tool_trace), "total": result.elapsed_ms}
        return {"result": result}

    async def analyze(self, issue_url: str) -> AnalysisResult:
        initial_state: AgentState = {
            "issue_url": str(issue_url), "tool_calls": 0, "evidence": [], "warnings": [],
            "started_at": time.perf_counter(), "replan_count": 0, "query_history": [],
            "eval_trace": [], "retrieval_methods_used": [], "needs_human_review": False,
        }
        try:
            state = await asyncio.wait_for(self.graph.ainvoke(initial_state), timeout=self.max_elapsed_seconds)
        except asyncio.TimeoutError as exc:
            raise AgentTimeoutError(f"分析超过 {self.max_elapsed_seconds:g} 秒总执行时限") from exc
        return state["result"]
