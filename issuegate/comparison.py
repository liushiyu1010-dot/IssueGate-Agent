"""Developer-only paired synthesis comparison; no extra product API endpoint."""
from __future__ import annotations

import asyncio
import hashlib
import json
import time
from copy import deepcopy

from issuegate.agent import IssueGateAgent
from issuegate.domain import Evidence, Issue
from issuegate.llm import ModelInvocationError


async def compare_snapshot(snapshot: dict, client_factory, repeats: int = 1) -> dict:
    if not 1 <= repeats <= 5:
        raise ValueError("repeats must be between 1 and 5")
    issue = Issue.model_validate(snapshot["issue"])
    evidence = [Evidence.model_validate(item) for item in snapshot["evidence"]]
    canonical = {"issue": issue.model_dump(mode="json"), "evidence": [item.model_dump(mode="json") for item in evidence]}
    digest = hashlib.sha256(json.dumps(canonical, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    report = {"comparison_scope": "synthesis_on_identical_evidence", "snapshot_sha256": digest, "runs": []}
    models = ["deepseek-flash", "deepseek-v4-pro"]
    for repetition in range(repeats):
        for model in models if repetition % 2 == 0 else reversed(models):
            client = client_factory(model)
            agent = IssueGateAgent(None, deepseek=client)
            state = {"issue": issue.model_copy(deep=True), "evidence": deepcopy(evidence), "tool_records": [], "tool_calls": 0, "started_at": time.perf_counter()}
            try:
                # Reuse the exact production synthesis and admission enforcement:
                # deep_synthesize produces the draft, guardrail enforces grounding.
                outcome = await asyncio.wait_for(agent._deep_synthesize(state), agent.max_elapsed_seconds)
                state.update(outcome)
                guarded = await agent._guardrail(state)
                result = guarded["result"]
                report["runs"].append({"model": model, "repetition": repetition + 1, "status": "ok", "result": result.model_dump(mode="json")})
            except (ModelInvocationError, asyncio.TimeoutError):
                report["runs"].append({"model": model, "repetition": repetition + 1, "status": "failed", "error": "模型调用失败或超时", "model_calls": list(getattr(client, "call_records", []))})
    return report
