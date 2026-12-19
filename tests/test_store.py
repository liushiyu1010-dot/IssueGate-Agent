from datetime import datetime, timezone

from issuegate.domain import Evidence
from issuegate.store import EvidenceStore


def test_fts_search_is_repository_scoped_and_time_bounded(tmp_path):
    store = EvidenceStore(tmp_path / "index.db")
    store.upsert(Evidence(id="old", kind="issue", repository="a/b", title="Export crash", excerpt="CSV export fails", url="https://github.com/a/b/issues/1", created_at=datetime(2025, 1, 1, tzinfo=timezone.utc)))
    store.upsert(Evidence(id="future", kind="issue", repository="a/b", title="Export crash fixed", excerpt="CSV export", url="https://github.com/a/b/issues/2", created_at=datetime(2027, 1, 1, tzinfo=timezone.utc)))
    store.upsert(Evidence(id="other", kind="issue", repository="x/y", title="Export crash", excerpt="CSV export", url="https://github.com/x/y/issues/3", created_at=datetime(2025, 1, 1, tzinfo=timezone.utc)))
    found = store.search("a/b", "export crash", cutoff=datetime(2026, 1, 1, tzinfo=timezone.utc))
    assert [item.id for item in found] == ["old"]


def test_search_returns_empty_for_punctuation_only_query(tmp_path):
    store = EvidenceStore(tmp_path / "index.db")
    assert store.search("a/b", "???") == []


def test_store_preserves_structured_duplicate_verification(tmp_path):
    store = EvidenceStore(tmp_path / "index.db")
    store.upsert(Evidence(id="issue-1", kind="issue", repository="a/b", title="Export crash", excerpt="Version 1.0", url="https://github.com/a/b/issues/1", verified_duplicate=True))

    found = store.search("a/b", "export crash")

    assert found[0].verified_duplicate is True


def test_store_preserves_code_snapshot_metadata(tmp_path):
    store = EvidenceStore(tmp_path / "index.db")
    store.upsert(Evidence(id="code-1", kind="code", repository="a/b", title="src/run.py", excerpt="def run(): pass", url="https://github.com/a/b/blob/abc/src/run.py", path="src/run.py", line_start=1, line_end=1, commit_sha="abc", retrieved_at="2026-09-10T00:00:00Z"))
    found = store.search("a/b", "run", kind="code")
    assert found[0].path == "src/run.py"
    assert found[0].commit_sha == "abc"
    assert found[0].line_start == 1
