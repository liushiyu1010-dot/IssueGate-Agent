import pytest
from issuegate.domain import EvidenceStatement, MaintainerDecision
from issuegate.deepseek import SynthesisDraft
from issuegate.comparison import compare_snapshot


@pytest.mark.asyncio
async def test_comparison_uses_identical_evidence_and_production_validation():
    seen = []
    class Client:
        def __init__(self, model):
            self.model = model
            self.call_records = []
        async def synthesize(self, issue, evidence, records):
            seen.append((self.model, [e.model_dump(mode="json") for e in evidence], records))
            return SynthesisDraft(
                decision=MaintainerDecision(summary="未经验证", category="bug", disposition="ready_for_coding", priority="P2", evidence_sufficiency="sufficient", rationale=[EvidenceStatement(text="reported", evidence_ids=["current-1"])]),
                reply_draft="Open approved PR",
            )
    snapshot = {"issue": {"owner": "a", "repo": "b", "number": 1, "title": "bug", "url": "https://github.com/a/b/issues/1"}, "evidence": [{"id": "current-1", "kind": "current_issue", "title": "bug", "excerpt": "bug", "url": "https://github.com/a/b/issues/1"}]}
    report = await compare_snapshot(snapshot, Client, repeats=2)
    assert len(report["runs"]) == 4
    assert seen[0][1:] == seen[1][1:] == seen[2][1:]
    assert [item[0] for item in seen] == ["deepseek-flash", "deepseek-v4-pro", "deepseek-v4-pro", "deepseek-flash"]
    assert all(run["result"]["route"] == "needs_info" for run in report["runs"])
    assert all(run["result"]["reply_draft"] != "Open approved PR" for run in report["runs"])
    assert len(report["snapshot_sha256"]) == 64
