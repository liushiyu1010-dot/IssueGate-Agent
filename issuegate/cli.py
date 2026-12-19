from __future__ import annotations

import argparse
import asyncio
import json
from getpass import getpass
from pathlib import Path

from issuegate.agent import IssueGateAgent
from issuegate.evaluation import aggregate_abcd, load_jsonl, run_abcd_evaluation
from issuegate.resources import load_demo_payload, load_evaluation_cases
from issuegate.service import DemoTools
from issuegate.service import deepseek_settings
from issuegate.comparison import compare_snapshot
from issuegate.deepseek import DeepSeekClient


async def run_demo() -> None:
    payload = load_demo_payload()
    result = await IssueGateAgent(DemoTools(payload)).analyze(payload["issue"]["url"])
    print(result.model_dump_json(indent=2))


def print_report(report: dict) -> None:
    print("strategy\tcases\tadoption\tcitation\tdup_f1\tavg_ms\tp95_ms\ttools")
    for strategy, values in sorted(report.items()):
        print(f"{strategy}\t{values['cases']}\t{values['adoption_rate']:.1%}\t{values['citation_support_rate']:.1%}\t{values['duplicate_f1']:.3f}\t{values['average_latency_ms']:.0f}\t{values['p95_latency_ms']:.0f}\t{values['average_tool_calls']:.1f}")


def _fmt(value: float, pattern: str = "{:.3f}") -> str:
    try:
        if value != value:  # NaN
            return "n/a"
        return pattern.format(value)
    except (ValueError, TypeError):
        return "n/a"


def print_abcd_report(report: dict) -> None:
    print("strategy\tcases\troute\tcategory\tdup_f1\trecall@k\tmrr\thit\tcit_supp\thalluc\tavg_ms\tp95_ms\ttools\treplans\tearly_stop")
    for strategy, values in sorted(report.items()):
        print(
            f"{strategy}\t{values['cases']}\t{_fmt(values['route_accuracy'], '{:.1%}')}\t"
            f"{_fmt(values['category_accuracy'], '{:.1%}')}\t{_fmt(values['duplicate_f1'])}\t"
            f"{_fmt(values['avg_recall_at_k'])}\t{_fmt(values['avg_mrr'])}\t{_fmt(values['hit_rate'], '{:.1%}')}\t"
            f"{_fmt(values['citation_support_rate'], '{:.1%}')}\t{_fmt(values['hallucination_rate'], '{:.1%}')}\t"
            f"{values['average_latency_ms']:.0f}\t{values['p95_latency_ms']:.0f}\t"
            f"{values['average_tool_calls']:.1f}\t{values['average_replans']:.1f}\t{_fmt(values['early_stop_rate'], '{:.1%}')}"
        )


async def run_evaluate(path: Path | None) -> None:
    cases = load_jsonl(path) if path else load_evaluation_cases()
    records = await run_abcd_evaluation(cases)
    print_abcd_report(aggregate_abcd(records))


def main() -> None:
    parser = argparse.ArgumentParser(prog="issuegate", description="GitHub Issue 智能分诊与开发准入助手")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("demo", help="运行无需网络和密钥的内置演示")
    evaluate = sub.add_parser("evaluate", help="运行 direct、fixed、agent 三组离线评测")
    evaluate.add_argument("path", type=Path, nargs="?", help="评测用例 JSONL；省略时使用内置用例")
    compare = sub.add_parser("compare", help="在同一份证据上对比 Flash/Pro 的方案生成")
    compare.add_argument("path", type=Path, help="包含 issue 与 evidence 的 JSON 快照")
    compare.add_argument("--output", type=Path, required=True)
    compare.add_argument("--repeats", type=int, default=1, choices=range(1, 6))
    args = parser.parse_args()
    if args.command == "demo":
        asyncio.run(run_demo())
    elif args.command == "evaluate":
        asyncio.run(run_evaluate(args.path))
    else:
        snapshot = json.loads(args.path.read_text(encoding="utf-8"))
        key, _, base_url = deepseek_settings()
        if not key:
            key = getpass("DeepSeek API Key（仅本机隐藏输入）: ").strip()
        if not key:
            parser.error("需要有效的 DeepSeek API Key")
        report = asyncio.run(compare_snapshot(snapshot, lambda model: DeepSeekClient(key, model=model, base_url=base_url), args.repeats))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"已保存 {len(report['runs'])} 次对照记录：{args.output}")
        print("此命令对比相同证据下的方案生成；不代表完整 Agent 检索能力或人工准确率。")


if __name__ == "__main__":
    main()
