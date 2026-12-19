"""Reproducible small-sample comparison. Run: python -m issuegate.real_evaluation."""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import tempfile
import time
from collections import defaultdict
from getpass import getpass
from pathlib import Path

from issuegate.agent import IssueGateAgent
from issuegate.deepseek import DeepSeekClient
from issuegate.embedding import BgeM3EmbeddingProvider
from issuegate.evaluation import FixtureContext, HybridEvaluationTools, ScriptedDeepSeek, load_jsonl
from issuegate.heuristics import analyze_issue
from issuegate.service import deepseek_settings


KINDS = ("dup", "needsinfo", "question", "feature", "hardneg")
NOT_MEASURED = "NOT_MEASURED"


def select_subset(cases: list[dict]) -> list[dict]:
    selected = []
    for kind in KINDS:
        pool = sorted((c for c in cases if c["case_type"] == kind), key=lambda c: hashlib.sha256(("issuegate-v4:" + c["case_id"]).encode()).hexdigest())
        if len(pool) < 4:
            raise ValueError(f"Not enough cases for {kind}")
        selected.extend(pool[:4])
    return selected


def failure_category(message: str) -> str:
    if "requested_tools" in message:
        return "Tool Selection Failure"
    if "retrieval JSON" in message or "检索规划格式" in message:
        return "Planning Failure"
    if "synthesis JSON" in message or "维护方案格式" in message:
        return "Synthesis Failure"
    return "Provider/API Failure"


def summarize(records: list[dict]) -> dict:
    groups = defaultdict(list)
    for row in records:
        groups[row["strategy"]].append(row)
    report = {}
    for strategy, rows in groups.items():
        n = len(rows)
        latencies = sorted(r["latency_ms"] for r in rows)
        def tokens(key):
            values = [r.get(key) for r in rows]
            return sum(values) if all(isinstance(v, int) for v in values) else NOT_MEASURED
        report[strategy] = {
            "cases": n, "execution_success_rate": sum(r["ok"] for r in rows) / n,
            "task_success_rate": NOT_MEASURED,
            "route_accuracy": sum(r["route_correct"] for r in rows) / n,
            "route_gold_scope": "Phase 10 原 gold，仅作历史口径；duplicate 与 V4 side candidate 不等价",
            "evidence_support_rate": NOT_MEASURED,
            "unsupported_claim_rate": NOT_MEASURED,
            "invalid_tool_call_rate": NOT_MEASURED,
            "average_tool_calls": sum(r["tool_calls"] for r in rows) / n,
            "average_replans": sum(r["replans"] for r in rows) / n,
            "early_stop_rate": sum(r["early_stop"] for r in rows) / n,
            "p50_latency_ms": latencies[math.ceil(n * .5) - 1],
            "p95_latency_ms": latencies[math.ceil(n * .95) - 1],
            "input_tokens": tokens("input_tokens"), "output_tokens": tokens("output_tokens"),
            "cost_per_issue": NOT_MEASURED,
            "guardrail_downgrade_count": sum(r["guardrail_downgrades"] for r in rows),
            "human_assessment": "需人工审核 task_success、证据语义支持、无依据断言；引用 ID 存在率不代替这些指标",
        }
    return report


class EvaluationTools(HybridEvaluationTools):
    async def search_discussion(self, issue):
        return [item for item in self.ctx._items if item.kind == "discussion"][:5]


def record_result(case, strategy, result, elapsed, calls, error=None):
    warnings = result.warnings if result else []
    failures = []
    if error:
        failures.append(failure_category(str(error)))
    if any("降级" in w or "取消" in w or "verified signal" in w for w in warnings):
        failures.append("Guardrail Downgrade")
    retrieved = {item.id for item in result.evidence if item.kind != "current_issue"} if result else set()
    relevant = set(case.get("retrieval_gold", {}).get("relevant_ids", []))
    if result and relevant and not retrieved.intersection(relevant):
        failures.append("Retrieval Failure")
    def total_tokens(key):
        if strategy != "D-real":
            return 0
        values = [c.get(key) for c in calls]
        return sum(values) if values and all(isinstance(v, int) for v in values) else None
    return {
        "case_id": case["case_id"], "strategy": strategy, "ok": error is None,
        "latency_ms": elapsed, "route_correct": bool(result and result.route.value == case["gold"]["route"]),
        "tool_calls": result.tool_calls if result else 0, "replans": result.replan_count if result else 0,
        "early_stop": bool(result and result.stop_reason == "sufficient_evidence"),
        "input_tokens": total_tokens("prompt_tokens"), "output_tokens": total_tokens("completion_tokens"),
        "guardrail_downgrades": int("Guardrail Downgrade" in failures),
        "failure_categories": failures,
        "failure_review_options": ["Retrieval Failure", "Planning Failure", "Tool Selection Failure", "Synthesis Failure", "Guardrail Downgrade", "Prompt Failure", "Provider/API Failure"],
        "error_type": type(error).__name__ if error else None,
        "error_message": str(error) if error else None,
        "human_review": {"task_success": None, "supported_claims": None, "total_claims": None, "unsupported_claims": None, "failure_category": None},
        "model_calls": calls, "result": result.model_dump(mode="json") if result else None,
    }


async def run(cases: list[dict], output: Path, api_key: str | None, model: str, base_url: str, evidence_snapshot: dict[str, dict] | None = None):
    embedder = BgeM3EmbeddingProvider()
    rows = []
    for case in cases:
        merged = case
        if evidence_snapshot is not None and case["case_id"] in evidence_snapshot:
            from issuegate.evidence_snapshot import merge_case
            merged = merge_case(case, evidence_snapshot[case["case_id"]])
        ctx = FixtureContext(merged, embedder=embedder)
        try:
            await ctx.index()
            for strategy in ("C-new", "D-scripted", "D-real"):
                if strategy == "D-real" and not api_key:
                    continue
                provider = DeepSeekClient(api_key, model=model, base_url=base_url) if strategy == "D-real" else ScriptedDeepSeek()
                started = time.perf_counter()
                result = None
                error = None
                try:
                    if strategy == "C-new":
                        evidence = await ctx.hybrid(ctx.issue.title)
                        result = analyze_issue(ctx.issue, evidence, tool_calls=1)
                    else:
                        result = await IssueGateAgent(EvaluationTools(ctx), deepseek=provider).analyze(str(ctx.issue.url))
                except Exception as exc:
                    error = exc
                row = record_result(case, strategy, result, round((time.perf_counter() - started) * 1000), list(provider.call_records), error)
                rows.append(row)
                with (output / "results.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                (output / "summary.json").write_text(json.dumps(summarize(rows), ensure_ascii=False, indent=2), encoding="utf-8")
                print(f"{case['case_id']} {strategy}: {'OK' if error is None else row['failure_categories']}", flush=True)
        finally:
            ctx.close()
    return rows


def main():
    parser = argparse.ArgumentParser(description="V4 固定证据真实 Agent 评测")
    parser.add_argument("--output", type=Path, required=True, help="新的产物目录，不覆盖已有结果")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--baselines-only", action="store_true")
    parser.add_argument("--ask-key", action="store_true", help="在本机终端隐式输入密钥，不保存")
    parser.add_argument("--model", default=None)
    parser.add_argument("--evidence-snapshot", type=Path, default=None, help="加载固定 Evidence Universe 快照目录，合并到每个 case（三组共享同一证据）")
    parser.add_argument("--subset", type=Path, default=None, help="可选子集 jsonl；默认用确定性 20 条抽样（用于 smoke）")
    args = parser.parse_args()
    output = args.output
    if output.exists():
        raise SystemExit("输出目录已存在，请指定新目录以保留旧实验")
    source = Path(__file__).parent / "resources/eval_real_world.jsonl"
    cases = load_jsonl(args.subset) if args.subset else select_subset(load_jsonl(source))
    output.mkdir(parents=True)
    subset = "".join(json.dumps(case, ensure_ascii=False) + "\n" for case in cases)
    (output / "subset.jsonl").write_text(subset, encoding="utf-8")
    key, configured_model, base_url = deepseek_settings()
    if args.ask_key:
        key = getpass("DeepSeek API Key (hidden): ").strip()
    if args.baselines_only:
        key = None
    evidence_snapshot: dict[str, dict] | None = None
    if args.evidence_snapshot:
        from issuegate.evidence_snapshot import load_snapshot
        snapshot_manifest, evidence_snapshot = load_snapshot(args.evidence_snapshot)
    manifest = {
        "sampling_rule": "各 case_type 按 sha256('issuegate-v4:' + case_id) 排序取前 4；不按模型结果选样本",
        "case_ids": [c["case_id"] for c in cases], "total": len(cases),
        "source_sha256_lf": hashlib.sha256(source.read_text(encoding="utf-8").encode()).hexdigest(),
        "subset_sha256_lf": hashlib.sha256(subset.encode()).hexdigest(),
        "embedding": "BAAI/bge-m3", "model": args.model or configured_model,
        "real_provider_state": "CONFIGURED_NOT_YET_RUN" if key else "BLOCKED_NO_CREDENTIAL",
        "evidence_snapshot": snapshot_manifest["whole_snapshot_sha256"] if evidence_snapshot else None,
        "scope": "真实 DeepSeek 规划/选工具/合成；检索使用冻结 Evidence，非 GitHub 在线检索",
        "limitations": ["Phase 10 原 gold 路由不完全适配 side candidate", "code_snapshots/document 覆盖受原数据限制", "任务成功和证据语义支持需人工评审", "无定价配置时 cost=NOT_MEASURED"],
    }
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.prepare_only:
        return
    if not key and not args.baselines_only:
        raise SystemExit("没有可用密钥；子集已保存。请在配置好的终端运行，或使用 --ask-key。")
    temp = output / "tmp"
    temp.mkdir()
    tempfile.tempdir = str(temp.resolve())
    asyncio.run(run(cases, output, key, args.model or configured_model, base_url, evidence_snapshot))


if __name__ == "__main__":
    main()
