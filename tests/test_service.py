from datetime import datetime, timezone

import pytest

from issuegate.domain import AnalysisResult, Evidence, Issue, Route
from issuegate.service import GitHubTools, analyze_github_issue
from issuegate.store import EvidenceStore
from issuegate.clues import TechnicalClues
from issuegate.github import GitHubError


def test_deepseek_environment_names_take_precedence(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "new-key")
    monkeypatch.setenv("OPENAI_API_KEY", "legacy-key")
    monkeypatch.setenv("DEEPSEEK_MODEL", "new-model")
    monkeypatch.setenv("OPENAI_MODEL", "legacy-model")
    monkeypatch.setenv("DEEPSEEK_BASE_URL", "https://new.example")
    from issuegate.service import deepseek_settings
    assert deepseek_settings() == ("new-key", "new-model", "https://new.example")


@pytest.mark.asyncio
async def test_code_search_recovers_from_wrong_explicit_path(tmp_path):
    reads = []
    class CodeClient:
        async def resolve_commit_sha(self, *args):
            return "abc"
        async def search_code_paths(self, owner, repo, query, ref, limit):
            assert "InMemoryStore" in query
            return ["pkg/store/memory.py"]
        async def fetch_code_file(self, owner, repo, path, ref, max_chars, **kwargs):
            reads.append(path)
            if path == "wrong.py":
                raise GitHubError("not found")
            return Evidence(id="code-real", kind="code", title=path, path=path, excerpt="class InMemoryStore: pass", commit_sha=ref, url=f"https://github.com/a/b/blob/{ref}/{path}")
    issue = Issue(owner="a", repo="b", number=1, title="InMemoryStore pagination", body="from pkg.store.memory import InMemoryStore", url="https://github.com/a/b/issues/1")
    tools = GitHubTools(CodeClient(), EvidenceStore(tmp_path / "code.db"))
    found = await tools.search_code(issue, TechnicalClues(paths=["wrong.py"]), "offset")
    assert found[0].path == "pkg/store/memory.py"
    assert len(reads) <= 5


class FakeGitHubClient:
    def __init__(self):
        self.repository_checked = False

    async def fetch_repository(self, owner, repo):
        self.repository_checked = True
        return {"private": False, "default_branch": "main"}

    async def fetch_issue(self, owner, repo, number):
        return Issue(owner=owner, repo=repo, number=number, title="Crash", url=f"https://github.com/{owner}/{repo}/issues/{number}")

    async def search_issues(self, issue, query, limit):
        return [Evidence(id="issue-3", kind="issue", repository=issue.repository, title="CSV export crash", excerpt="TypeError on version 1.2", url="https://github.com/acme/demo/issues/3", created_at="2026-01-01T00:00:00Z")]

    async def fetch_markdown_docs(self, owner, repo):
        return [Evidence(id="doc-1", kind="document", repository=f"{owner}/{repo}", title="Export guide", excerpt="Configure CSV export", url=f"https://github.com/{owner}/{repo}/blob/main/export.md")]


@pytest.mark.asyncio
async def test_live_fetch_checks_public_repository_before_issue(tmp_path):
    client = FakeGitHubClient()
    tools = GitHubTools(client, store=EvidenceStore(tmp_path / "evidence.db"))

    await tools.fetch_issue("https://github.com/acme/demo/issues/8")

    assert client.repository_checked is True


@pytest.mark.asyncio
async def test_live_issue_search_indexes_and_queries_fts_with_cutoff(tmp_path):
    store = EvidenceStore(tmp_path / "evidence.db")
    tools = GitHubTools(FakeGitHubClient(), store=store)
    issue = Issue(owner="acme", repo="demo", number=8, title="CSV export crash", url="https://github.com/acme/demo/issues/8", created_at=datetime(2026, 2, 1, tzinfo=timezone.utc))

    found = await tools.search_issues(issue, "CSV export crash")

    assert [item.id for item in found] == ["issue-3"]
    assert store.count("acme/demo") == 1


@pytest.mark.asyncio
async def test_live_doc_search_indexes_and_queries_fts(tmp_path):
    store = EvidenceStore(tmp_path / "evidence.db")
    tools = GitHubTools(FakeGitHubClient(), store=store)
    issue = Issue(owner="acme", repo="demo", number=8, title="How to configure export", url="https://github.com/acme/demo/issues/8")

    found = await tools.search_docs(issue, "export guide")

    assert [item.id for item in found] == ["doc-1"]
    assert store.count("acme/demo") == 1


@pytest.mark.asyncio
async def test_hybrid_doc_search_keeps_all_semantic_candidates(tmp_path):
    docs = [
        Evidence(
            id=f"doc-{index}", kind="document", repository="acme/demo",
            title=f"Export guide {index}", excerpt=f"Configure export option {index}",
            url=f"https://github.com/acme/demo/blob/main/docs/{index}.md",
        )
        for index in range(12)
    ]

    class DocsClient(FakeGitHubClient):
        async def fetch_markdown_docs(self, owner, repo):
            return docs

    class RecordingRetriever:
        def __init__(self):
            self.indexed = []

        async def index_evidence(self, items):
            self.indexed.extend(items)
            for item in items:
                store.upsert(item)

        async def search(self, *, issue, query, kind, methods, k, cutoff=None):
            return store.search(issue.repository, query, kind=kind, cutoff=cutoff, limit=k)

    store = EvidenceStore(tmp_path / "docs.db")
    retriever = RecordingRetriever()
    tools = GitHubTools(DocsClient(), store=store, retriever=retriever)
    issue = Issue(owner="acme", repo="demo", number=8, title="Export guide", url="https://github.com/acme/demo/issues/8")

    await tools.search_docs(issue, "export guide", methods=("hybrid",))

    assert {item.id for item in retriever.indexed} == {item.id for item in docs}
    assert store.count("acme/demo") == 12


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["document", "issue"])
async def test_bm25_search_does_not_build_vectors(tmp_path, kind):
    class RecordingRetriever:
        def __init__(self):
            self.index_calls = 0

        async def index_evidence(self, items):
            self.index_calls += 1

        async def search(self, *, issue, query, kind, methods, k, cutoff=None):
            return store.search(issue.repository, query, kind=kind, cutoff=cutoff, limit=k)

    store = EvidenceStore(tmp_path / "bm25.db")
    retriever = RecordingRetriever()
    tools = GitHubTools(FakeGitHubClient(), store=store, retriever=retriever)
    issue = Issue(owner="acme", repo="demo", number=8, title="Export guide", url="https://github.com/acme/demo/issues/8")

    if kind == "document":
        found = await tools.search_docs(issue, "export guide", methods=("bm25",))
    else:
        found = await tools.search_issues(issue, "export crash", methods=("bm25",))

    assert retriever.index_calls == 0
    assert [item.id for item in found] == (["doc-1"] if kind == "document" else ["issue-3"])


@pytest.mark.asyncio
async def test_analyze_uses_request_level_model(monkeypatch):
    captured = {}

    class FakeDeepSeek:
        def __init__(self, api_key, model, base_url):
            captured["model"] = model

    class FakeClient:
        def __init__(self, token=None):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

    class FakeAgent:
        def __init__(self, tools, enhancer=None, deepseek=None, **kwargs):
            captured["deepseek"] = deepseek

        async def analyze(self, issue_url):
            issue = Issue(owner="acme", repo="demo", number=8, title="Crash", url=issue_url)
            return AnalysisResult(issue=issue, category="bug", route=Route.NEEDS_INFO, confidence=0.5, reply_draft="base")

    monkeypatch.setenv("OPENAI_API_KEY", "local-test-key")
    monkeypatch.setenv("OPENAI_MODEL", "deepseek-flash")
    monkeypatch.setattr("issuegate.service.DeepSeekClient", FakeDeepSeek)
    monkeypatch.setattr("issuegate.service.GitHubClient", FakeClient)
    monkeypatch.setattr("issuegate.service.IssueGateAgent", FakeAgent)

    await analyze_github_issue(
        "https://github.com/acme/demo/issues/8",
        model="deepseek-v4-pro",
        allowed_models={"deepseek-flash", "deepseek-v4-pro"},
    )

    assert captured["model"] == "deepseek-v4-pro"
    assert captured["deepseek"] is not None
