"""Fixed, cacheable Evidence Universe for the V4 real-agent evaluation.

Builds a per-case snapshot of GitHub evidence (issue comments, historical
issues, README/docs, and source code) frozen at each case's cutoff, caches it
to disk, and emits a manifest with per-case content hashes. C-new, D-scripted
and D-real then load the *same* snapshot so the only variable left is workflow
and real-LLM behaviour.

This is a supplement to the frozen ``eval_real_world.jsonl``; it never mutates
that file. The snapshot lives under ``artifacts/`` (gitignored) while the
builder, loader and manifest schema live here in source.

Security: the GitHub token is read from ``GITHUB_TOKEN``, used only for
read-only GitHub API calls, and never logged, echoed, or written into any
snapshot / manifest / artifact.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from issuegate.domain import Evidence, Issue
from issuegate.evaluation import load_jsonl
from issuegate.github import GitHubClient
from issuegate.real_evaluation import select_subset
from issuegate.secrets import github_token

SNAPSHOT_SCHEMA_VERSION = 1
SNAPSHOT_PREFIX = "snap-"


def _parse_cutoff(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"cutoff must be timezone-aware: {value}")
    return parsed


def _namespaced(evidence: Evidence) -> Evidence:
    copy = evidence.model_copy(deep=True)
    copy.id = f"{SNAPSHOT_PREFIX}{evidence.id}"
    return copy


def _with_commit_date(evidence: Evidence, commit_date: datetime | None) -> Evidence:
    copy = evidence.model_copy(deep=True)
    copy.created_at = commit_date or None
    return copy


def _to_json(evidence: Evidence) -> dict[str, Any]:
    return evidence.model_dump(mode="json")


def _frozen_issue_numbers(case: dict[str, Any]) -> set[int]:
    numbers: set[int] = set()
    for item in case.get("historical_issues", []):
        match = re.search(r"/issues/(\d+)", str(item.get("url", "")))
        if match:
            numbers.add(int(match.group(1)))
    return numbers


async def fetch_case_evidence(client: GitHubClient, case: dict[str, Any]) -> dict[str, Any]:
    """Fetch the evidence universe for one case, all frozen at ``case["cutoff"]``."""
    issue = Issue.model_validate(case["issue"])
    cutoff = _parse_cutoff(case["cutoff"])
    owner, repo, number = issue.owner, issue.repo, issue.number
    repository = issue.repository

    commit_sha, commit_date = await client.resolve_commit_before(owner, repo, cutoff)
    ref = commit_sha or "HEAD"

    try:
        default_branch = (await client.fetch_repository(owner, repo)).get("default_branch", "main")
    except Exception:
        default_branch = "main"

    # Issue comments before cutoff (kind="discussion").
    comments = [_to_json(_namespaced(item)) for item in await client.fetch_issue_discussion(owner, repo, number, cutoff=cutoff)]

    # Additional historical issues as retrieval candidates, excluding anything
    # already frozen in the case (which keeps its own ids, e.g. the dup target).
    frozen_numbers = _frozen_issue_numbers(case)
    history: list[Evidence] = []
    try:
        for item in await client.search_issues(issue, issue.title, limit=8):
            match = re.search(r"issue-(\d+)", item.id)
            if match and int(match.group(1)) in frozen_numbers:
                continue
            if item.created_at is not None and item.created_at > cutoff:
                continue
            history.append(_namespaced(item))
    except Exception:
        history = []

    # Docs and source code at the pre-cutoff commit (avoids future leakage).
    docs = [_with_commit_date(_namespaced(item), commit_date) for item in await client.fetch_markdown_docs(owner, repo, ref=ref, limit=20)]
    code: list[Evidence] = []
    try:
        paths = await client.search_code_paths(owner, repo, issue.title, ref, limit=5)
        for path in paths:
            item = await client.fetch_code_file(owner, repo, path, ref, query=issue.title)
            code.append(_with_commit_date(_namespaced(item), commit_date))
    except Exception:
        code = []

    return {
        "case_id": case["case_id"],
        "repository": repository,
        "issue_number": number,
        "cutoff": case["cutoff"],
        "commit_ref": commit_sha,
        "commit_date": commit_date.isoformat() if commit_date else None,
        "default_branch": default_branch,
        "evidence": {
            "historical_issues": [_to_json(item) for item in history],
            "comments": comments,
            "documents": [_to_json(item) for item in docs],
            "code_snapshots": [_to_json(item) for item in code],
        },
    }


def _case_snapshot_hash(evidence: dict[str, Any]) -> str:
    payload = json.dumps(evidence, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _kind_of(item: dict[str, Any]) -> str:
    return str(item.get("kind", "unknown"))


def _subset_hash(cases: list[dict[str, Any]]) -> str:
    payload = "".join(json.dumps(case, ensure_ascii=False) + "\n" for case in cases)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_snapshot(
    cases: list[dict[str, Any]],
    output: Path,
    token: str | None,
    raw_concurrency: int = 5,
) -> dict[str, Any]:
    """Fetch and cache the evidence universe for ``cases``; returns the manifest."""
    if output.exists() and any(output.iterdir()):
        raise SystemExit(f"输出目录 {output} 非空，请指定新目录以保留旧快照")
    output.mkdir(parents=True, exist_ok=True)
    cases_dir = output / "cases"
    cases_dir.mkdir()

    manifest_entries: list[dict[str, Any]] = []

    async def _run() -> None:
        async with GitHubClient(token=token, raw_concurrency=raw_concurrency) as client:
            for case in cases:
                result = await fetch_case_evidence(client, case)
                entry = {
                    "case_id": result["case_id"],
                    "repository": result["repository"],
                    "issue_number": result["issue_number"],
                    "cutoff": result["cutoff"],
                    "commit_ref": result["commit_ref"],
                    "commit_date": result["commit_date"],
                    "default_branch": result["default_branch"],
                    "evidence_count": {key: len(value) for key, value in result["evidence"].items()},
                    "source_types": sorted({_kind_of(item) for items in result["evidence"].values() for item in items} | {"repository"}),
                    "case_snapshot_sha256": _case_snapshot_hash(result["evidence"]),
                }
                manifest_entries.append(entry)
                (cases_dir / f"{result['case_id']}.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
                print(f"snapshot {result['case_id']}: {entry['evidence_count']}", flush=True)

    asyncio.run(_run())

    manifest = {
        "schema_version": SNAPSHOT_SCHEMA_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "subset_sha256_lf": _subset_hash(cases),
        "total_cases": len(cases),
        "cases": manifest_entries,
        "whole_snapshot_sha256": hashlib.sha256(
            json.dumps([entry["case_snapshot_sha256"] for entry in sorted(manifest_entries, key=lambda e: e["case_id"])], ensure_ascii=False).encode("utf-8")
        ).hexdigest(),
    }
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def load_snapshot(path: Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Return ``(manifest, case_id -> snapshot_case)`` from a snapshot directory."""
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    cases: dict[str, dict[str, Any]] = {}
    for entry in manifest["cases"]:
        cases[entry["case_id"]] = json.loads((path / "cases" / f"{entry['case_id']}.json").read_text(encoding="utf-8"))
    return manifest, cases


def merge_case(case: dict[str, Any], snapshot_case: dict[str, Any]) -> dict[str, Any]:
    """Return a new case dict with snapshot evidence merged in; never mutates ``case``.

    Frozen evidence (already in the case) is preserved verbatim; snapshot evidence
    is appended under the same keys, so the FixtureContext indexes one universe.
    """
    merged = json.loads(json.dumps(case))
    for key in ("historical_issues", "comments", "documents", "code_snapshots"):
        merged.setdefault(key, []).extend(snapshot_case.get("evidence", {}).get(key, []))
    return merged


def default_subset() -> list[dict[str, Any]]:
    source = Path(__file__).parent / "resources/eval_real_world.jsonl"
    return select_subset(load_jsonl(source))


def main() -> None:
    parser = argparse.ArgumentParser(description="构建 V4 固定 Evidence Universe 快照（read-only GitHub）")
    parser.add_argument("--output", type=Path, required=True, help="新快照目录，不覆盖已有结果")
    parser.add_argument("--subset", type=Path, default=None, help="可选子集 jsonl；默认用确定性 20 条抽样")
    parser.add_argument("--limit", type=int, default=None, help="只构建前 N 条（smoke test）")
    args = parser.parse_args()

    token = github_token()
    if not token:
        print("CREDENTIAL REQUIRED: 请在本地环境设置 GITHUB_TOKEN 后重新运行（read-only GitHub API）。")
        raise SystemExit(2)

    cases = load_jsonl(args.subset) if args.subset else default_subset()
    if args.limit:
        cases = cases[: args.limit]
    manifest = build_snapshot(cases, args.output, token)
    print(f"snapshot manifest written: {args.output / 'manifest.json'}")
    print(f"whole_snapshot_sha256: {manifest['whole_snapshot_sha256']}")


if __name__ == "__main__":
    main()
