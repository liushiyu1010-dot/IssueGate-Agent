from __future__ import annotations

import json
import math
import os
import shutil
import tempfile
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

from issuegate.agent import IssueGateAgent
from issuegate.clues import TechnicalClues
from issuegate.deepseek import RetrievalPlan, SynthesisDraft
from issuegate.domain import AffectedCode, Evidence, EvidenceStatement, Issue, MaintainerDecision, MaintenancePlan, Route
from issuegate.embedding import EmbeddingProvider, HashEmbeddingProvider
from issuegate.heuristics import analyze_issue, classify_issue
from issuegate.retrieval import HybridRetriever
from issuegate.store import EvidenceStore
from issuegate.vectorstore import NumpyVectorStore


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def _ratio(numerator: int | float, denominator: int | float) -> float:
    return float(numerator / denominator) if denominator else 0.0


def evaluate_records(records: Iterable[dict[str, Any]]) -> dict[str, dict[str, float | int]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[record.get("strategy", "unknown")].append(record)
    report: dict[str, dict[str, float | int]] = {}
    for strategy, rows in grouped.items():
        true_positive = sum(bool(row.get("predicted_duplicate")) and bool(row.get("actual_duplicate")) for row in rows)
        false_positive = sum(bool(row.get("predicted_duplicate")) and not bool(row.get("actual_duplicate")) for row in rows)
        false_negative = sum(not bool(row.get("predicted_duplicate")) and bool(row.get("actual_duplicate")) for row in rows)
        precision = _ratio(true_positive, true_positive + false_positive)
        recall = _ratio(true_positive, true_positive + false_negative)
        latencies = sorted(float(row.get("latency_ms", 0)) for row in rows)
        p95_index = max(0, math.ceil(0.95 * len(latencies)) - 1)
        supported = sum(int(row.get("citations_supported", 0)) for row in rows)
        total_citations = sum(int(row.get("citations_total", 0)) for row in rows)
        report[strategy] = {
            "cases": len(rows),
            "adoption_rate": _ratio(sum(int(row.get("adoption_score", 0)) >= 1 for row in rows), len(rows)),
            "citation_support_rate": _ratio(supported, total_citations),
            "duplicate_precision": precision,
            "duplicate_recall": recall,
            "duplicate_f1": _ratio(2 * precision * recall, precision + recall),
            "average_latency_ms": _ratio(sum(latencies), len(rows)),
            "p95_latency_ms": latencies[p95_index] if latencies else 0.0,
            "average_tool_calls": _ratio(sum(float(row.get("tool_calls", 0)) for row in rows), len(rows)),
        }
    return report


def evaluate_file(path: str | Path) -> dict[str, dict[str, float | int]]:
    return evaluate_records(load_jsonl(path))


class EvaluationTools:
    def __init__(self, case: dict[str, Any]):
        self.issue = Issue.model_validate(case["issue"])
        self.cutoff = datetime.fromisoformat(case["cutoff"].replace("Z", "+00:00"))
        if self.cutoff.tzinfo is None or self.cutoff.utcoffset() is None:
            raise ValueError("Evaluation cutoff must include a UTC offset")
        self.issues = self._before_cutoff(case.get("historical_issues", []))
        self.docs = self._before_cutoff(case.get("documents", []))

    def _before_cutoff(self, values: list[dict[str, Any]]) -> list[Evidence]:
        evidence = [Evidence.model_validate(item) for item in values]
        if any(item.created_at and (item.created_at.tzinfo is None or item.created_at.utcoffset() is None) for item in evidence):
            raise ValueError("Evidence created_at must include a UTC offset")
        return [item for item in evidence if item.created_at is None or item.created_at <= self.cutoff]

    async def fetch_issue(self, url: str) -> Issue:
        return self.issue

    async def search_docs(self, issue: Issue, query: str, methods: tuple[str, ...] = ("hybrid",)) -> list[Evidence]:
        return self.docs[:5]

    async def search_issues(self, issue: Issue, query: str, methods: tuple[str, ...] = ("hybrid",)) -> list[Evidence]:
        return self.issues[:5]


def _score_prediction(case: dict[str, Any], strategy: str, result: Any, latency_ms: float) -> dict[str, Any]:
    gold = case["gold"]
    category_correct = result.category == gold["category"]
    route_correct = result.route.value == gold["route"]
    adoption_score = 2 if category_correct and route_correct else (1 if route_correct else 0)
    known = {item.id for item in result.evidence}
    supported = sum(citation_id in known for citation_id in result.citation_ids)
    return {
        "case_id": case["case_id"],
        "strategy": strategy,
        "adoption_score": adoption_score,
        "citations_supported": supported,
        "citations_total": len(result.citation_ids),
        "predicted_duplicate": result.route is Route.DUPLICATE_REVIEW,
        "actual_duplicate": bool(gold["duplicate"]),
        "latency_ms": latency_ms,
        "tool_calls": result.tool_calls,
        "category": result.category,
        "route": result.route.value,
        "citation_ids": result.citation_ids,
    }


async def run_strategy_evaluation(cases: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for case in cases:
        if not case.get("cutoff"):
            raise ValueError(f"Evaluation case {case.get('case_id', '<unknown>')} is missing cutoff")
        tools = EvaluationTools(case)

        started = time.perf_counter()
        direct = analyze_issue(tools.issue, [], tool_calls=1)
        records.append(_score_prediction(case, "direct", direct, (time.perf_counter() - started) * 1000))

        started = time.perf_counter()
        fixed_evidence = [*await tools.search_issues(tools.issue, tools.issue.title), *await tools.search_docs(tools.issue, tools.issue.title)]
        fixed = analyze_issue(tools.issue, fixed_evidence, tool_calls=3)
        fixed.elapsed_ms = int((time.perf_counter() - started) * 1000)
        records.append(_score_prediction(case, "fixed", fixed, fixed.elapsed_ms))

        started = time.perf_counter()
        agent = await IssueGateAgent(tools).analyze(str(tools.issue.url))
        records.append(_score_prediction(case, "agent", agent, (time.perf_counter() - started) * 1000))
    return records


# ---------------------------------------------------------------------------
# A/B/C/D 评测链（Hybrid RAG + Agentic RAG）
#
# A = direct（无检索，直接规则/LLM分诊）
# B = fts5（BM25 固定检索）
# C = hybrid（BM25 + Vector + RRF 固定检索）
# D = hybrid + agentic（动态检索 + evidence_evaluate + replan）
# ---------------------------------------------------------------------------


def retrieval_metrics(retrieved_ids: list[str], relevant_ids: set[str]) -> dict[str, float]:
    if not relevant_ids:
        return {"recall_at_k": float("nan"), "mrr": float("nan"), "hit": float("nan")}
    top = retrieved_ids
    relevant = set(relevant_ids)
    found = [item_id for item_id in top if item_id in relevant]
    recall = len(found) / len(relevant)
    mrr = 0.0
    for index, item_id in enumerate(top):
        if item_id in relevant:
            mrr = 1.0 / (index + 1)
            break
    hit = 1.0 if found else 0.0
    return {"recall_at_k": recall, "mrr": mrr, "hit": hit}


def _safe_mean(values: Iterable[float]) -> float:
    finite = [value for value in values if isinstance(value, (int, float)) and not math.isnan(value)]
    return sum(finite) / len(finite) if finite else float("nan")


class FixtureContext:
    """The single 'evidence universe' for one case: indexes every fixture item once.

    A/B/C/D all read from this context, so they share the same embeddings,
    cutoff, and gold labels — the three铁律 in spec section 16.
    """

    def __init__(self, case: dict[str, Any], embedder: EmbeddingProvider | None = None):
        self.case = case
        self.issue = Issue.model_validate(case["issue"])
        self.cutoff = datetime.fromisoformat(case["cutoff"].replace("Z", "+00:00"))
        self._tmpdir = tempfile.mkdtemp(prefix="issuegate_eval_")
        db_path = os.path.join(self._tmpdir, "index.db")
        self.store = EvidenceStore(db_path)
        self.embedder = embedder if embedder is not None else HashEmbeddingProvider()
        self.retriever = HybridRetriever(self.store, NumpyVectorStore(), self.embedder)
        self.relevant_ids: set[str] = set()
        self.expected_paths: set[str] = set()
        gold = case.get("retrieval_gold") or {}
        if isinstance(gold.get("relevant_ids"), list):
            self.relevant_ids = set(str(item) for item in gold["relevant_ids"])
        if isinstance(gold.get("expected_paths"), list):
            self.expected_paths = set(str(item) for item in gold["expected_paths"])
        self._index()

    def _before_cutoff(self, values: list[dict[str, Any]]) -> list[Evidence]:
        evidence = [Evidence.model_validate(item) for item in values]
        return [item for item in evidence if item.created_at is None or item.created_at <= self.cutoff]

    def _index(self) -> None:
        items: list[Evidence] = []
        items.extend(self._before_cutoff(self.case.get("historical_issues", [])))
        items.extend(self._before_cutoff(self.case.get("documents", [])))
        items.extend(self._before_cutoff(self.case.get("comments", [])))
        items.extend(self._before_cutoff(self.case.get("discussions", [])))
        items.extend(self._before_cutoff(self.case.get("code_snapshots", [])))
        # Indexing is async; run it synchronously in the caller's event loop.
        self._items = items

    async def index(self) -> None:
        await self.retriever.index_evidence(self._items)

    async def bm25(self, query: str, k: int = 5) -> list[Evidence]:
        return self.store.search(self.issue.repository, query, cutoff=self.cutoff, limit=k)

    async def hybrid(self, query: str, k: int = 5) -> list[Evidence]:
        return await self.retriever.search(issue=self.issue, query=query, cutoff=self.cutoff, k=k)

    def close(self) -> None:
        shutil.rmtree(self._tmpdir, ignore_errors=True)


class ScriptedDeepSeek:
    """Deterministic stand-in for the DeepSeek planner/synthesizer in offline eval.

    It is NOT a real LLM: planning and synthesis mirror the rule-based
    classifier so the agentic loop (retrieve → evaluate → replan) can be
    exercised without a paid API call or network. Real LLM quality is out of
    scope for the offline A/B/C/D run and is marked NOT_MEASURED.
    """

    model = "scripted-deepseek"

    def __init__(self):
        self.call_records: list[dict[str, object]] = []

    async def plan_retrieval(self, issue: Issue, clues: TechnicalClues) -> RetrievalPlan:
        category = classify_issue(issue)
        if category in {"question", "documentation"}:
            tools = ["docs"]
        elif category == "feature":
            tools = ["history"]
        else:
            tools = ["history", "code"]
        return RetrievalPlan(
            category=category, clues=clues, evidence_gaps=[],
            requested_tools=tools, queries=[issue.title] * len(tools),
            retrieval_methods=["hybrid"] * len(tools), needs_retrieval=True,
        )

    async def synthesize(self, issue: Issue, evidence: list[Evidence], tool_records: list[dict[str, object]]) -> SynthesisDraft:
        base = analyze_issue(issue, evidence, 0, 0)
        disposition = {
            Route.DOCS_HELP: "docs_help",
            Route.NEEDS_INFO: "needs_info",
            Route.DUPLICATE_REVIEW: "duplicate_review",
            Route.READY_FOR_CODING: "ready_for_coding",
            Route.DECLINE: "decline",
        }[base.route]
        sufficiency = "sufficient" if disposition in {"docs_help", "duplicate_review", "ready_for_coding"} else "insufficient"
        plan = None
        if base.route is Route.READY_FOR_CODING:
            code = [item for item in evidence if item.kind == "code"]
            if code:
                first = code[0]
                plan = MaintenancePlan(
                    problem_mechanism=base.conclusion,
                    affected_code=[AffectedCode(path=first.path or "", symbol=first.symbol, reason="规则定位", evidence_id=first.id, commit_sha=first.commit_sha)],
                    recommended_approach="脚本化最小维护方案（离线评测，非真实方案）",
                    implementation_steps=["定位并修复相关代码"],
                    test_plan=["复现测试通过"],
                    acceptance_criteria=["问题不再复现"],
                )
        decision = MaintainerDecision(
            summary=base.conclusion, category=base.category, disposition=disposition,
            priority="P2", impact_scope=[], evidence_sufficiency=sufficiency,
            rationale=[EvidenceStatement(text="基于规则分诊与检索证据", evidence_ids=base.citation_ids)],
            maintainer_actions=[base.next_action],
        )
        return SynthesisDraft(decision=decision, maintenance_plan=plan, reply_draft=base.reply_draft)


class HybridEvaluationTools:
    def __init__(self, ctx: FixtureContext):
        self.ctx = ctx

    async def fetch_issue(self, url: str) -> Issue:
        return self.ctx.issue

    async def search_docs(self, issue: Issue, query: str, methods: tuple[str, ...] = ("hybrid",)) -> list[Evidence]:
        return await self.ctx.retriever.search(issue=issue, query=query, kind="document", methods=methods, cutoff=self.ctx.cutoff, k=5)

    async def search_issues(self, issue: Issue, query: str, methods: tuple[str, ...] = ("hybrid",)) -> list[Evidence]:
        return await self.ctx.retriever.search(issue=issue, query=query, kind="issue", methods=methods, cutoff=self.ctx.cutoff, k=5)

    async def search_code(self, issue: Issue, clues: TechnicalClues, query: str, methods: tuple[str, ...] = ("hybrid",)) -> list[Evidence]:
        return await self.ctx.retriever.search(issue=issue, query=query, kind="code", methods=methods, cutoff=self.ctx.cutoff, k=5)


def _score_abcd_record(case: dict[str, Any], strategy: str, result: Any, retrieved_ids: list[str], latency_ms: float, ctx: FixtureContext) -> dict[str, Any]:
    gold = case["gold"]
    category_correct = result.category == gold.get("category")
    route_correct = result.route.value == gold.get("route")
    known = {item.id for item in result.evidence}
    supported = sum(citation_id in known for citation_id in result.citation_ids)
    rmetrics = retrieval_metrics(retrieved_ids, ctx.relevant_ids)
    return {
        "case_id": case["case_id"],
        "strategy": strategy,
        "adoption_score": 2 if category_correct and route_correct else (1 if route_correct else 0),
        "category_correct": category_correct,
        "route_correct": route_correct,
        "predicted_duplicate": result.route is Route.DUPLICATE_REVIEW,
        "actual_duplicate": bool(gold.get("duplicate")),
        "citations_supported": supported,
        "citations_total": len(result.citation_ids),
        "recall_at_k": rmetrics["recall_at_k"],
        "mrr": rmetrics["mrr"],
        "hit": rmetrics["hit"],
        "retrieved_ids": retrieved_ids,
        "tool_calls": result.tool_calls,
        "replan_count": getattr(result, "replan_count", 0),
        "stop_reason": result.stop_reason,
        "needs_human_review": result.needs_human_review,
        "latency_ms": latency_ms,
        "category": result.category,
        "route": result.route.value,
        "citation_ids": result.citation_ids,
    }


async def run_abcd_evaluation(cases: Iterable[dict[str, Any]], embedder: EmbeddingProvider | None = None) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for case in cases:
        if not case.get("cutoff"):
            raise ValueError(f"Evaluation case {case.get('case_id', '<unknown>')} is missing cutoff")
        ctx = FixtureContext(case, embedder=embedder)
        try:
            await ctx.index()

            started = time.perf_counter()
            direct = analyze_issue(ctx.issue, [], tool_calls=1)
            records.append(_score_abcd_record(case, "A", direct, [], (time.perf_counter() - started) * 1000, ctx))

            started = time.perf_counter()
            bm25_evidence = await ctx.bm25(ctx.issue.title)
            fixed_b = analyze_issue(ctx.issue, bm25_evidence, tool_calls=3)
            records.append(_score_abcd_record(case, "B", fixed_b, [item.id for item in bm25_evidence], (time.perf_counter() - started) * 1000, ctx))

            started = time.perf_counter()
            hybrid_evidence = await ctx.hybrid(ctx.issue.title)
            fixed_c = analyze_issue(ctx.issue, hybrid_evidence, tool_calls=3)
            records.append(_score_abcd_record(case, "C", fixed_c, [item.id for item in hybrid_evidence], (time.perf_counter() - started) * 1000, ctx))

            started = time.perf_counter()
            agent = await IssueGateAgent(HybridEvaluationTools(ctx), deepseek=ScriptedDeepSeek()).analyze(str(ctx.issue.url))
            d_retrieved = [item.id for item in agent.evidence if item.kind != "current_issue"]
            records.append(_score_abcd_record(case, "D", agent, d_retrieved, (time.perf_counter() - started) * 1000, ctx))
        finally:
            ctx.close()
    return records


def aggregate_abcd(records: Iterable[dict[str, Any]]) -> dict[str, dict[str, float | int]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[record.get("strategy", "unknown")].append(record)
    report: dict[str, dict[str, float | int]] = {}
    for strategy, rows in grouped.items():
        tp = sum(bool(row.get("predicted_duplicate")) and bool(row.get("actual_duplicate")) for row in rows)
        fp = sum(bool(row.get("predicted_duplicate")) and not bool(row.get("actual_duplicate")) for row in rows)
        fn = sum(not bool(row.get("predicted_duplicate")) and bool(row.get("actual_duplicate")) for row in rows)
        precision = _ratio(tp, tp + fp)
        recall = _ratio(tp, tp + fn)
        latencies = sorted(float(row.get("latency_ms", 0)) for row in rows)
        p95_index = max(0, math.ceil(0.95 * len(latencies)) - 1)
        supported = sum(int(row.get("citations_supported", 0)) for row in rows)
        total_citations = sum(int(row.get("citations_total", 0)) for row in rows)
        stop_reasons = [row.get("stop_reason") for row in rows if row.get("stop_reason")]
        report[strategy] = {
            "cases": len(rows),
            "route_accuracy": _ratio(sum(bool(row.get("route_correct")) for row in rows), len(rows)),
            "category_accuracy": _ratio(sum(bool(row.get("category_correct")) for row in rows), len(rows)),
            "adoption_rate": _ratio(sum(int(row.get("adoption_score", 0)) >= 1 for row in rows), len(rows)),
            "citation_support_rate": _ratio(supported, total_citations),
            "hallucination_rate": _ratio(total_citations - supported, total_citations),
            "duplicate_precision": precision,
            "duplicate_recall": recall,
            "duplicate_f1": _ratio(2 * precision * recall, precision + recall),
            "avg_recall_at_k": _safe_mean(row.get("recall_at_k") for row in rows),
            "avg_mrr": _safe_mean(row.get("mrr") for row in rows),
            "hit_rate": _safe_mean(row.get("hit") for row in rows),
            "average_tool_calls": _ratio(sum(float(row.get("tool_calls", 0)) for row in rows), len(rows)),
            "average_replans": _ratio(sum(float(row.get("replan_count", 0)) for row in rows), len(rows)),
            "early_stop_rate": _ratio(sum(row.get("stop_reason") == "sufficient_evidence" for row in rows), len(rows)),
            "average_latency_ms": _ratio(sum(latencies), len(rows)),
            "p95_latency_ms": latencies[p95_index] if latencies else 0.0,
        }
    return report


# ---------------------------------------------------------------------------
# Retrieval-only comparison (BM25 vs Vector vs Hybrid) for H2.
# ---------------------------------------------------------------------------


def _recall_at(top_ids: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return float("nan")
    return len(set(top_ids[:k]) & relevant) / len(relevant)


def _mrr_at(top_ids: list[str], relevant: set[str]) -> float:
    if not relevant:
        return float("nan")
    for index, item_id in enumerate(top_ids):
        if item_id in relevant:
            return 1.0 / (index + 1)
    return 0.0


def _hit_at(top_ids: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return float("nan")
    return 1.0 if set(top_ids[:k]) & relevant else 0.0


def _rank_of(relevant: set[str], top_ids: list[str]) -> int | None:
    for index, item_id in enumerate(top_ids):
        if item_id in relevant:
            return index
    return None


async def run_retrieval_comparison(cases: Iterable[dict[str, Any]], embedder: EmbeddingProvider | None = None, k: int = 5) -> list[dict[str, Any]]:
    """Compare BM25 / Vector / Hybrid top-k against retrieval_gold per case."""
    rows: list[dict[str, Any]] = []
    for case in cases:
        if not case.get("cutoff"):
            raise ValueError(f"case {case.get('case_id')} missing cutoff")
        ctx = FixtureContext(case, embedder=embedder)
        try:
            await ctx.index()
            query = ctx.issue.title
            relevant = ctx.relevant_ids
            bm25_ids = [item.id for item in await ctx.bm25(query, k)]
            vector_ids = [item.id for item in await ctx.retriever.search(issue=ctx.issue, query=query, methods=("vector",), k=k)]
            hybrid_ids = [item.id for item in await ctx.retriever.search(issue=ctx.issue, query=query, methods=("hybrid",), k=k)]

            def _metrics(ids):
                return {
                    "top": ids,
                    "recall@1": _recall_at(ids, relevant, 1),
                    "recall@3": _recall_at(ids, relevant, 3),
                    "recall@5": _recall_at(ids, relevant, 5),
                    "mrr": _mrr_at(ids, relevant),
                    "hit": _hit_at(ids, relevant, k),
                }

            ranks = {
                "bm25": _rank_of(relevant, bm25_ids),
                "vector": _rank_of(relevant, vector_ids),
                "hybrid": _rank_of(relevant, hybrid_ids),
            }
            best = min((r for r in ranks.values() if r is not None), default=None)
            winners = [name for name, r in ranks.items() if r == best] if best is not None else []
            rows.append({
                "case_id": case["case_id"],
                "query": query,
                "relevant": sorted(relevant),
                "bm25": _metrics(bm25_ids),
                "vector": _metrics(vector_ids),
                "hybrid": _metrics(hybrid_ids),
                "winner": winners,
                "gold_rank": ranks,
            })
        finally:
            ctx.close()
    return rows


def summarize_retrieval_comparison(rows: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    strategies = ("bm25", "vector", "hybrid")
    summary: dict[str, dict[str, float]] = {}
    for strategy in strategies:
        summary[strategy] = {
            "recall@1": _safe_mean(row[strategy]["recall@1"] for row in rows),
            "recall@3": _safe_mean(row[strategy]["recall@3"] for row in rows),
            "recall@5": _safe_mean(row[strategy]["recall@5"] for row in rows),
            "mrr": _safe_mean(row[strategy]["mrr"] for row in rows),
            "hit_rate": _safe_mean(row[strategy]["hit"] for row in rows),
            "wins": sum(strategy in row["winner"] for row in rows),
        }
    return summary
