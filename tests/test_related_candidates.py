from issuegate.domain import AnalysisResult, Evidence, Issue, Relation, Route
from issuegate.heuristics import analyze_issue


def _issue(title="Export crashes with TypeError", body="Version: 1.2\nOS: Windows\nSteps: click CSV\nExpected: download\nActual: TypeError"):
    return Issue(owner="acme", repo="demo", number=8, title=title, body=body, url="https://github.com/acme/demo/issues/8")


def _candidate(id_, title, excerpt, *, semantic=None, verified=False):
    return Evidence(
        id=id_, kind="issue", repository="acme/demo", title=title, excerpt=excerpt,
        url=f"https://github.com/acme/demo/issues/{id_.split('-')[-1]}",
        similarity_score=semantic, retrieval_method="hybrid" if semantic is not None else None,
        embedding_model="bge-m3" if semantic is not None else None,
        verified_duplicate=verified,
    )


def test_needs_info_with_candidate_keeps_route_and_adds_actions():
    issue = _issue("It crashes", "It crashes with TypeError")
    candidate = _candidate("issue-3", "It crashes", "It crashes with TypeError", semantic=0.7)
    result = analyze_issue(issue, [candidate])
    assert result.route is Route.NEEDS_INFO
    assert result.possibly_related
    assert "review_related_issue" in result.secondary_actions
    assert "request_more_info" in result.secondary_actions
    assert result.needs_human_review is True


def test_semantic_high_lexical_low_is_possibly_not_confirmed():
    issue = _issue("Program hangs when saving data to file", "Version: 1.2\nOS: Windows\nSteps: save\nExpected: saved\nActual: freezes")
    candidate = _candidate("issue-20", "CSV export throws an exception", "Generating the spreadsheet crashes the app", semantic=0.72)
    result = analyze_issue(issue, [candidate])
    assert result.possibly_related
    assert result.related_issues == []


def test_semantic_0_99_without_marker_cannot_confirm():
    issue = _issue("Program hangs when saving data to file", "Version: 1.2\nOS: Windows\nSteps: save\nExpected: saved\nActual: freezes")
    candidate = _candidate("issue-20", "CSV export throws an exception", "Saving the spreadsheet crashes the app", semantic=0.99, verified=False)
    result = analyze_issue(issue, [candidate])
    assert result.related_issues == []
    assert result.possibly_related[0].relation is Relation.POSSIBLY_RELATED


def test_hard_negative_candidate_does_not_change_route():
    issue = _issue()
    # similar keyword but different bug — surfaced as candidate, route unchanged.
    candidate = _candidate("issue-61", "PDF export is slow", "PDF generation takes one minute", semantic=0.6)
    result = analyze_issue(issue, [candidate])
    assert result.route is Route.READY_FOR_CODING
    assert result.possibly_related


def test_verified_duplicate_marker_produces_confirmed_route():
    issue = _issue()
    candidate = _candidate("issue-3", "Export crashes with TypeError", "Version 1.2 on Windows. CSV export TypeError.", semantic=0.8, verified=True)
    result = analyze_issue(issue, [candidate])
    assert result.route is Route.DUPLICATE_REVIEW
    assert result.related_issues[0].relation is Relation.CONFIRMED_DUPLICATE


def test_no_candidate_old_behavior_unchanged():
    issue = _issue()
    result = analyze_issue(issue, [])
    assert result.possibly_related == []
    assert result.related_issues == []
    assert result.route is Route.READY_FOR_CODING
    assert result.needs_human_review is False


def test_old_analysis_result_json_deserializes():
    old = {
        "issue": {"owner": "acme", "repo": "demo", "number": 7, "title": "Crash", "body": "Steps", "url": "https://github.com/acme/demo/issues/7"},
        "category": "bug", "route": "needs_info", "confidence": 0.4, "reply_draft": "请补充信息。",
    }
    result = AnalysisResult.model_validate(old)
    assert result.possibly_related == []
    assert result.secondary_actions == []


def test_new_fields_serialize():
    issue = _issue("It crashes", "It crashes")
    candidate = _candidate("issue-3", "It crashes", "It crashes", semantic=0.7)
    result = analyze_issue(issue, [candidate])
    dumped = result.model_dump(mode="json")
    assert "possibly_related" in dumped
    assert "secondary_actions" in dumped
    assert dumped["possibly_related"][0]["issue_number"] == 3
