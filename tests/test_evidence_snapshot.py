import json

import httpx
import pytest

from issuegate import evidence_snapshot as es
from issuegate.github import GitHubClient


def _case():
    return {
        "case_id": "rw-dup-1",
        "case_type": "dup",
        "repository": "a/b",
        "cutoff": "2026-02-01T00:00:00Z",
        "issue": {
            "owner": "a", "repo": "b", "number": 1,
            "title": "Export crash", "body": "repro",
            "url": "https://github.com/a/b/issues/1",
            "created_at": "2026-01-15T00:00:00Z",
        },
        "gold": {"route": "duplicate_review"},
        "historical_issues": [
            {"id": "issue-2", "kind": "issue", "repository": "a/b", "title": "dup",
             "excerpt": "same", "url": "https://github.com/a/b/issues/2", "created_at": "2025-01-01T00:00:00Z"}
        ],
        "retrieval_gold": {"relevant_ids": ["issue-2"]},
    }


def _make_client():
    def api_handler(request):
        path = request.url.path
        if path == "/repos/a/b/commits":
            return httpx.Response(200, json=[{"sha": "abc123", "commit": {"author": {"date": "2025-12-01T00:00:00Z"}}}])
        if path == "/repos/a/b":
            return httpx.Response(200, json={"private": False, "default_branch": "main", "html_url": "https://github.com/a/b"})
        if path == "/repos/a/b/issues/1/comments":
            return httpx.Response(200, json=[
                {"id": 111, "created_at": "2025-01-01T00:00:00Z", "body": "old comment", "html_url": "https://github.com/a/b/issues/1#issuecomment-111"},
                {"id": 222, "created_at": "2026-03-01T00:00:00Z", "body": "future comment", "html_url": "https://github.com/a/b/issues/1#issuecomment-222"},
            ])
        if path == "/search/issues":
            return httpx.Response(200, json={"items": [
                {"number": 9, "title": "older related", "body": "body", "html_url": "https://github.com/a/b/issues/9", "created_at": "2025-06-01T00:00:00Z"}
            ]})
        if path.startswith("/repos/a/b/git/trees/"):
            return httpx.Response(200, json={"tree": [
                {"type": "blob", "path": "README.md"},
                {"type": "blob", "path": "export.py"},
            ]})
        return httpx.Response(404, json={"message": "not found"})

    def raw_handler(request):
        if request.url.path.endswith("README.md"):
            return httpx.Response(200, text="# README\nSetup guide.")
        if request.url.path.endswith("export.py"):
            return httpx.Response(200, text="def export():\n    return 1\n")
        return httpx.Response(404, text="not found")

    return GitHubClient(token="secret-token", transport=httpx.MockTransport(api_handler), raw_transport=httpx.MockTransport(raw_handler))


@pytest.mark.asyncio
async def test_fetch_case_evidence_cutoff_and_namespacing():
    client = _make_client()
    result = await es.fetch_case_evidence(client, _case())
    await client.close()

    assert result["commit_ref"] == "abc123"
    assert result["commit_date"] == "2025-12-01T00:00:00+00:00"

    comments = result["evidence"]["comments"]
    assert [c["id"] for c in comments] == ["snap-comment-111"]  # future comment dropped by cutoff
    assert comments[0]["created_at"].startswith("2025-01-01")

    # Historical issues: excludes frozen issue-2 (number 2 already frozen), keeps issue 9 namespaced.
    history = result["evidence"]["historical_issues"]
    assert [h["id"] for h in history] == ["snap-issue-9"]

    docs = result["evidence"]["documents"]
    assert [d["id"] for d in docs] == ["snap-doc-README-md"]
    assert docs[0]["created_at"] == "2025-12-01T00:00:00Z"

    code = result["evidence"]["code_snapshots"]
    assert len(code) == 1
    assert code[0]["id"].startswith("snap-code-export-py")
    assert code[0]["created_at"] == "2025-12-01T00:00:00Z"


def test_merge_case_preserves_frozen_and_appends_snapshot():
    case = _case()
    original = json.dumps(case)
    snapshot = {
        "evidence": {
            "historical_issues": [{"id": "snap-issue-9", "kind": "issue", "repository": "a/b", "title": "x", "excerpt": "y", "url": "https://github.com/a/b/issues/9"}],
            "comments": [], "documents": [], "code_snapshots": [],
        }
    }
    merged = es.merge_case(case, snapshot)

    assert json.dumps(case) == original  # frozen case not mutated
    assert [h["id"] for h in merged["historical_issues"]] == ["issue-2", "snap-issue-9"]
    assert merged["case_id"] == case["case_id"]


def test_build_and_load_snapshot_roundtrip_hash_and_no_secret(tmp_path, monkeypatch):
    async def fake_fetch(client, case):
        return {
            "case_id": case["case_id"], "repository": "a/b", "issue_number": 1,
            "cutoff": case["cutoff"], "commit_ref": "abc123", "commit_date": "2025-12-01T00:00:00+00:00",
            "default_branch": "main",
            "evidence": {
                "historical_issues": [],
                "comments": [{"id": "snap-comment-1", "kind": "discussion", "repository": "a/b", "title": "t", "excerpt": "e", "url": "https://github.com/a/b/issues/1#issuecomment-1"}],
                "documents": [],
                "code_snapshots": [],
            },
        }

    monkeypatch.setattr(es, "fetch_case_evidence", fake_fetch)
    manifest = es.build_snapshot([_case()], tmp_path, "secret-token-123")

    assert manifest["total_cases"] == 1
    assert len(manifest["whole_snapshot_sha256"]) == 64
    entry = manifest["cases"][0]
    assert len(entry["case_snapshot_sha256"]) == 64
    assert entry["evidence_count"] == {"historical_issues": 0, "comments": 1, "documents": 0, "code_snapshots": 0}

    # Determinism: rebuilding into a second dir yields the same whole-snapshot hash.
    second = tmp_path.parent / "snap2"
    manifest2 = es.build_snapshot([_case()], second, "secret-token-123")
    assert manifest2["whole_snapshot_sha256"] == manifest["whole_snapshot_sha256"]

    # Token never leaks into any written file.
    for path in list(tmp_path.rglob("*")) + list(second.rglob("*")):
        if path.is_file():
            assert "secret-token-123" not in path.read_text(encoding="utf-8")

    loaded_manifest, loaded_cases = es.load_snapshot(tmp_path)
    assert loaded_manifest["whole_snapshot_sha256"] == manifest["whole_snapshot_sha256"]
    assert loaded_cases["rw-dup-1"]["evidence"]["comments"][0]["id"] == "snap-comment-1"


def test_build_snapshot_refuses_nonempty_output(tmp_path):
    (tmp_path / "existing.txt").write_text("x")
    with pytest.raises(SystemExit):
        es.build_snapshot([_case()], tmp_path, "token")
