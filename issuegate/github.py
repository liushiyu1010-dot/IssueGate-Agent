from __future__ import annotations

import asyncio
import os
import re
from datetime import datetime, timezone
from pathlib import PurePosixPath
from typing import Any

import httpx

from issuegate.domain import Evidence, Issue


ISSUE_URL = re.compile(r"^https://github\.com/([^/]+)/([^/]+)/issues/(\d+)/?$")
CODE_SUFFIXES = {".py", ".js", ".ts", ".tsx", ".jsx", ".go", ".rs", ".java", ".kt", ".c", ".h", ".cpp", ".cs", ".rb", ".php"}
MAX_ISSUE_BODY_CHARS = max(1000, int(os.getenv("ISSUEGATE_MAX_ISSUE_BODY_CHARS", "20000")))


class GitHubError(RuntimeError):
    """A user-facing GitHub API failure."""


def parse_issue_url(url: str) -> tuple[str, str, int]:
    match = ISSUE_URL.match(url.strip())
    if not match:
        raise ValueError("请输入标准 GitHub Issue 链接，例如 https://github.com/owner/repo/issues/123")
    if match.group(1).lower() == "owner" and match.group(2).lower() == "repo":
        raise ValueError("owner/repo/issues/123 是格式占位示例，请粘贴一个真实的公开 GitHub Issue 链接")
    return match.group(1), match.group(2), int(match.group(3))


def validate_repo_path(path: str) -> str:
    clean = path.strip().replace("\\", "/")
    candidate = PurePosixPath(clean)
    if not clean or clean.startswith("/") or re.match(r"^[A-Za-z]:", clean) or "://" in clean or ".." in candidate.parts:
        raise ValueError("path must be a safe repository-relative path")
    return candidate.as_posix()


class GitHubClient:
    def __init__(
        self,
        token: str | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        raw_transport: httpx.AsyncBaseTransport | None = None,
        raw_concurrency: int = 5,
    ):
        headers = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        self._client = httpx.AsyncClient(base_url="https://api.github.com", headers=headers, transport=transport, timeout=20)
        self._raw_client = httpx.AsyncClient(transport=raw_transport, timeout=20)
        self._raw_concurrency = max(1, raw_concurrency)

    async def __aenter__(self) -> "GitHubClient":
        return self

    async def __aexit__(self, *args: object) -> None:
        await self.close()

    async def close(self) -> None:
        await self._client.aclose()
        await self._raw_client.aclose()

    async def _get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        try:
            response = await self._client.get(path, params=params)
        except httpx.TimeoutException as exc:
            raise GitHubError("GitHub 接口请求超时") from exc
        except httpx.HTTPError as exc:
            raise GitHubError("无法连接 GitHub 接口") from exc
        if response.status_code == 403 and response.headers.get("x-ratelimit-remaining") == "0":
            raise GitHubError("GitHub 匿名 API 已触发限流（配额已用完），这与 Issue 链接是否有效无关；请稍后重试或提供 GitHub 个人访问令牌")
        if response.status_code == 404:
            raise GitHubError("Issue 不存在、仓库不可见或令牌无权访问")
        if response.is_error:
            raise GitHubError(f"GitHub API 返回 {response.status_code}")
        return response.json()

    async def fetch_issue(self, owner: str, repo: str, number: int) -> Issue:
        data = await self._get(f"/repos/{owner}/{repo}/issues/{number}")
        if "pull_request" in data:
            raise GitHubError("该链接指向 Pull Request，不是 Issue")
        return Issue(
            owner=owner,
            repo=repo,
            number=data["number"],
            title=data.get("title", ""),
            body=(data.get("body") or "")[:MAX_ISSUE_BODY_CHARS],
            url=data.get("html_url", f"https://github.com/{owner}/{repo}/issues/{number}"),
            state=data.get("state", "open"),
            labels=[label.get("name", "") for label in data.get("labels", []) if label.get("name")],
            created_at=data.get("created_at"),
        )

    async def fetch_repository(self, owner: str, repo: str) -> dict[str, Any]:
        data = await self._get(f"/repos/{owner}/{repo}")
        if data.get("private") is True:
            raise GitHubError("IssueGate 仅支持公开仓库分析")
        return {
            "private": False,
            "default_branch": data.get("default_branch", "main"),
            "html_url": data.get("html_url", f"https://github.com/{owner}/{repo}"),
        }

    async def resolve_commit_sha(self, owner: str, repo: str, ref: str = "HEAD") -> str:
        data = await self._get(f"/repos/{owner}/{repo}/commits/{ref}")
        sha = data.get("sha") if isinstance(data, dict) else None
        if not isinstance(sha, str) or not sha:
            raise GitHubError("无法解析仓库 commit SHA")
        return sha

    async def resolve_commit_before(self, owner: str, repo: str, cutoff: datetime) -> tuple[str, datetime | None]:
        """Latest commit at or before ``cutoff``, to avoid future leakage in evidence snapshots.

        Falls back to HEAD when the repository has no commit before the cutoff.
        Returns ``(sha, author_date)``; ``author_date`` is None on fallback.
        """
        if cutoff.tzinfo is None or cutoff.utcoffset() is None:
            raise ValueError("cutoff must be timezone-aware")
        until = cutoff.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        data = await self._get(f"/repos/{owner}/{repo}/commits", {"until": until, "per_page": 1})
        items = data if isinstance(data, list) else []
        if not items:
            return await self.resolve_commit_sha(owner, repo, "HEAD"), None
        commit = items[0]
        sha = commit.get("sha") if isinstance(commit, dict) else None
        if not isinstance(sha, str) or not sha:
            raise GitHubError("无法解析 cutoff 前的 commit SHA")
        date_value = None
        if isinstance(commit, dict) and isinstance(commit.get("commit"), dict):
            raw = commit["commit"].get("author", {}).get("date") if isinstance(commit["commit"].get("author"), dict) else None
            if isinstance(raw, str):
                try:
                    date_value = datetime.fromisoformat(raw.replace("Z", "+00:00"))
                except ValueError:
                    date_value = None
        return sha, date_value

    async def fetch_issue_discussion(self, owner: str, repo: str, number: int, cutoff: datetime | str | None = None, comment_limit: int = 20) -> list[Evidence]:
        data = await self._get(f"/repos/{owner}/{repo}/issues/{number}/comments", {"per_page": min(comment_limit, 100)})
        cutoff_time = cutoff
        if isinstance(cutoff_time, str):
            cutoff_time = datetime.fromisoformat(cutoff_time.replace("Z", "+00:00"))
        result: list[Evidence] = []
        for item in data[:comment_limit]:
            created = item.get("created_at")
            created_time = datetime.fromisoformat(created.replace("Z", "+00:00")) if created else None
            if cutoff_time and created_time and created_time > cutoff_time:
                continue
            result.append(Evidence(id=f"comment-{item.get('id')}", kind="discussion", repository=f"{owner}/{repo}", title=f"Issue #{number} discussion", excerpt=(item.get("body") or "")[:2000], url=item.get("html_url") or f"https://github.com/{owner}/{repo}/issues/{number}", created_at=created_time, retrieved_at=datetime.now(timezone.utc)))
        return result

    async def search_code_paths(self, owner: str, repo: str, query: str, ref: str, limit: int = 5) -> list[str]:
        data = await self._get(f"/repos/{owner}/{repo}/git/trees/{ref}", {"recursive": "1"})
        query = re.sub(r"repo:\S+", " ", query)
        query = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", query)
        stop = {owner.lower(), repo.lower(), "search", "asearch", "src", "libs", "python"}
        tokens = {token.lower() for token in re.findall(r"[A-Za-z0-9]+", query) if len(token) > 2 and token.lower() not in stop}
        candidates = []
        for item in data.get("tree", []):
            path = item.get("path", "")
            if item.get("type") != "blob" or PurePosixPath(path).suffix.lower() not in CODE_SUFFIXES:
                continue
            score = sum(token in path.lower() for token in tokens)
            if score:
                if any(part in {"tests", "test", "examples"} for part in PurePosixPath(path).parts):
                    score *= 0.4
                candidates.append((score, path))
        candidates.sort(key=lambda value: (-value[0], len(value[1]), value[1]))
        return [path for _, path in candidates[: min(limit, 5)]]

    async def fetch_code_file(self, owner: str, repo: str, path: str, ref: str, max_chars: int = 8000, query: str = "") -> Evidence:
        clean_path = validate_repo_path(path)
        raw_url = f"https://raw.githubusercontent.com/{owner}/{repo}/{ref}/{clean_path}"
        try:
            response = await self._raw_client.get(raw_url)
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise GitHubError(f"无法读取源码文件 {clean_path}") from exc
        safe_id = re.sub(r"[^A-Za-z0-9]+", "-", clean_path).strip("-")
        text = response.text
        start = 0
        context_start = None
        if len(text) > max_chars and query:
            terms = set(re.findall(r"[a-zA-Z_][a-zA-Z0-9_]{2,}", query.lower()))
            offsets = []
            offset = 0
            for line in text.splitlines(keepends=True):
                score = len(terms & set(re.findall(r"[a-zA-Z_][a-zA-Z0-9_]{2,}", line.lower())))
                offsets.append((score, offset))
                offset += len(line)
            if any(score for score, _ in offsets):
                # Rank local implementation blocks, not a single class/import line.
                block = max(range(len(offsets)), key=lambda i: sum(score for score, _ in offsets[i:i + 50]))
                hits = [pos for score, pos in offsets[block:block + 50] if score]
                best = hits[len(hits) // 2]
                if clean_path.endswith(".py"):
                    import ast
                    try:
                        tree = ast.parse(text)
                        functions = [node for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))]
                        def relevance(node):
                            return sum(
                                getattr(child, "id", getattr(child, "attr", "")).lower() in terms
                                for child in ast.walk(node) if isinstance(child, (ast.Name, ast.Attribute))
                            )
                        if functions:
                            target = max(functions, key=relevance)
                            if relevance(target):
                                lines = text.splitlines(keepends=True)
                                best = sum(len(line) for line in lines[:target.lineno - 1])
                                callers = [node for node in functions if any(
                                    isinstance(child, ast.Call) and (
                                        isinstance(child.func, ast.Attribute) and child.func.attr == target.name
                                        or isinstance(child.func, ast.Name) and child.func.id == target.name
                                    ) for child in ast.walk(node)
                                )]
                                first_line = min([target.lineno, *(node.lineno for node in callers)])
                                last_line = max([target.end_lineno, *(node.end_lineno for node in callers)])
                                if sum(len(line) for line in lines[first_line - 1:last_line]) <= max_chars:
                                    context_start = sum(len(line) for line in lines[:first_line - 1])
                    except SyntaxError:
                        pass
                start = max(0, best - max_chars // 3)
                start = text.rfind("\n", 0, start) + 1
                if context_start is not None:
                    start = context_start
        excerpt = text[start:start + max_chars]
        line_start = text.count("\n", 0, start) + 1
        line_end = line_start + max(0, len(excerpt.splitlines()) - 1)
        return Evidence(id=f"code-{safe_id}-{ref[:8]}", kind="code", repository=f"{owner}/{repo}", title=clean_path, excerpt=excerpt, url=f"https://github.com/{owner}/{repo}/blob/{ref}/{clean_path}#L{line_start}-L{line_end}", path=clean_path, line_start=line_start, line_end=line_end, commit_sha=ref, retrieved_at=datetime.now(timezone.utc))

    async def search_issues(self, issue: Issue, query: str, limit: int = 5) -> list[Evidence]:
        data = await self._get("/search/issues", {"q": f"repo:{issue.repository} is:issue {query}", "per_page": limit})
        evidence: list[Evidence] = []
        for item in data.get("items", []):
            if item.get("number") == issue.number:
                continue
            created_at = item.get("created_at")
            if issue.created_at and created_at and datetime.fromisoformat(created_at.replace("Z", "+00:00")) > issue.created_at:
                continue
            body = item.get("body") or ""
            evidence.append(Evidence(id=f"issue-{item['number']}", kind="issue", repository=issue.repository, title=item.get("title", ""), excerpt=body[:500], url=item.get("html_url", ""), created_at=created_at))
        return evidence[:limit]

    async def fetch_markdown_docs(self, owner: str, repo: str, limit: int = 20, ref: str = "HEAD") -> list[Evidence]:
        tree = await self._get(f"/repos/{owner}/{repo}/git/trees/{ref}", {"recursive": "1"})
        candidates = [item for item in tree.get("tree", []) if item.get("type") == "blob" and PurePosixPath(item.get("path", "")).suffix.lower() in {".md", ".mdx"}]
        semaphore = asyncio.Semaphore(self._raw_concurrency)

        async def fetch_one(path: str) -> Evidence | None:
            safe_id = re.sub(r"[^A-Za-z0-9]+", "-", path).strip("-")
            raw_url = f"https://raw.githubusercontent.com/{owner}/{repo}/{ref}/{path}"
            try:
                async with semaphore:
                    response = await self._raw_client.get(raw_url)
                if response.is_success:
                    return Evidence(id=f"doc-{safe_id}", kind="document", repository=f"{owner}/{repo}", title=path, excerpt=response.text[:4000], url=f"https://github.com/{owner}/{repo}/blob/{ref}/{path}")
            except httpx.HTTPError:
                pass
            return None

        fetched = await asyncio.gather(*(fetch_one(item["path"]) for item in candidates[:limit]))
        return [item for item in fetched if item is not None]
