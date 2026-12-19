import pytest
from fastapi.testclient import TestClient

from issuegate.domain import Evidence, Issue, Route
from issuegate.heuristics import analyze_issue
from issuegate.reviews import ReviewStore, ReviewConflict


def sample():
    issue = Issue(owner="a", repo="b", number=1, title="Export crash", body="error", url="https://github.com/a/b/issues/1")
    candidate = Evidence(id="issue-2", kind="issue", repository="a/b", title="Export crash", excerpt="error", url="https://github.com/a/b/issues/2")
    return analyze_issue(issue, [candidate])


def test_rejection_persists_and_restores_original_workflow(tmp_path):
    path = tmp_path / "reviews.db"
    saved = ReviewStore(path).save_analysis(sample())
    review = saved.human_reviews[0]
    result = ReviewStore(path).decide(review.review_id, "rejected_duplicate", "维护者", "不同原因", 0)
    restored = ReviewStore(path).read_analysis(saved.analysis_id)
    assert restored == result
    assert restored.route is Route.NEEDS_INFO
    assert restored.missing_information == sample().missing_information
    assert restored.human_reviews[0].decision == "rejected_duplicate"
    assert not restored.needs_human_review
    assert "request_more_info" in restored.secondary_actions
    assert "review_related_issue" not in restored.secondary_actions


def test_confirmation_is_local_human_signal_and_can_be_corrected(tmp_path):
    store = ReviewStore(tmp_path / "reviews.db")
    saved = store.save_analysis(sample())
    review = saved.human_reviews[0]
    confirmed = store.decide(review.review_id, "confirmed_duplicate", "维护者", "相同复现", 0)
    assert confirmed.route is Route.DUPLICATE_REVIEW
    assert confirmed.human_reviews[0].source == "human"
    assert confirmed.human_reviews[0].reviewed_at
    assert confirmed.related_issues[0].relation.value == "confirmed_duplicate"
    rejected = store.decide(review.review_id, "rejected_duplicate", "维护者", "更正", 1)
    assert rejected.route is Route.NEEDS_INFO
    assert rejected.related_issues == []
    assert rejected.missing_information == saved.missing_information


def test_conflict_unknown_review_and_snapshot_isolation(tmp_path):
    store = ReviewStore(tmp_path / "reviews.db")
    first = store.save_analysis(sample())
    second = store.save_analysis(sample())
    rid = first.human_reviews[0].review_id
    store.decide(rid, "rejected_duplicate", "维护者", "", 0)
    with pytest.raises(ReviewConflict):
        store.decide(rid, "confirmed_duplicate", "另一维护者", "", 0)
    with pytest.raises(KeyError):
        store.read_review("missing")
    assert store.read_analysis(second.analysis_id).human_reviews[0].decision == "pending"


def test_api_review_contract_and_reload(tmp_path, monkeypatch):
    from issuegate.api import app
    monkeypatch.setenv("ISSUEGATE_DB_PATH", str(tmp_path / "api.db"))
    client = TestClient(app)
    saved = client.post("/api/demo").json()
    rid = saved["human_reviews"][0]["review_id"]
    payload = {"decision": "rejected_duplicate", "reviewer": "维护者", "reason": "不同问题", "expected_version": 0}
    assert client.get(f"/api/reviews/{rid}").json()["decision"] == "pending"
    response = client.post(f"/api/reviews/{rid}/decision", json=payload)
    assert response.status_code == 200
    assert client.get(f"/api/analyses/{saved['analysis_id']}").json() == response.json()
    assert client.post(f"/api/reviews/{rid}/decision", json=payload).status_code == 409
    assert client.get("/api/reviews/missing").status_code == 404
    assert client.post(f"/api/reviews/{rid}/decision", json={**payload, "decision": "made_up"}).status_code == 422
