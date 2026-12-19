from issuegate.domain import Evidence, Issue, Relation, Route
from issuegate.heuristics import analyze_issue, classify_issue, missing_information


def bug(body: str) -> Issue:
    return Issue(owner="acme", repo="demo", number=8, title="Export crashes with TypeError", body=body, url="https://github.com/acme/demo/issues/8")


def test_classifies_common_issue_types():
    assert classify_issue(bug("traceback error")) == "bug"
    assert classify_issue(Issue(owner="a", repo="b", number=1, title="Feature request: dark mode", url="https://github.com/a/b/issues/1")) == "feature"
    assert classify_issue(Issue(owner="a", repo="b", number=1, title="How do I configure SSO?", url="https://github.com/a/b/issues/1")) == "question"
    assert classify_issue(Issue(owner="a", repo="b", number=1, title="Performance regression: O(n^2) runner", url="https://github.com/a/b/issues/1")) == "performance"
    assert classify_issue(Issue(owner="a", repo="b", number=1, title="Flaky test fails intermittently in CI", url="https://github.com/a/b/issues/1")) == "test_flake"


def test_rule_confidence_varies_with_evidence_and_completeness():
    sparse = bug("crash")
    partial = bug("Version: 1.2\nOS: Linux\nActual: traceback error")
    assert analyze_issue(sparse, []).route is Route.NEEDS_INFO
    assert analyze_issue(partial, []).route is Route.NEEDS_INFO
    assert analyze_issue(sparse, []).confidence != analyze_issue(partial, []).confidence


def test_bug_completeness_requires_version_environment_steps_expected_actual():
    missing = missing_information(bug("Version: 1.2\nWindows 11\nSteps to reproduce:\n1. export"), "bug")
    assert missing == ["预期行为", "实际行为或完整报错"]


def test_incomplete_bug_routes_to_clarification():
    result = analyze_issue(bug("It crashes"), [])
    assert result.route is Route.NEEDS_INFO
    assert "版本" in result.missing_information
    assert "请补充" in result.reply_draft


def test_incomplete_bug_stays_in_clarification_even_with_similar_history():
    issue = bug("It crashes with TypeError")
    candidate = Evidence(id="issue-3", kind="issue", repository="acme/demo", title=issue.title, excerpt="It crashes with TypeError", url="https://github.com/acme/demo/issues/3")

    result = analyze_issue(issue, [candidate])

    assert result.route is Route.NEEDS_INFO
    assert result.possibly_related
    assert result.citation_ids == ["issue-3"]


def test_complete_bug_routes_to_coding_with_packet():
    issue = bug("Version: 1.2\nOS: Windows 11\nSteps to reproduce:\n1. Open export\n2. Click CSV\nExpected: file downloads\nActual: TypeError stack trace")
    result = analyze_issue(issue, [])
    assert result.route is Route.READY_FOR_CODING
    assert result.coding_packet is not None
    assert result.coding_packet.affected_version == "1.2"
    assert len(result.coding_packet.reproduction_steps) == 2


def test_related_issue_uses_three_level_relation_and_evidence():
    issue = bug("Version: 1.2\nOS: Windows\nSteps: click CSV\nExpected: download\nActual: TypeError")
    candidate = Evidence(id="issue-3", kind="issue", repository="acme/demo", title="Export crashes with TypeError", excerpt="Version 1.2 on Windows. CSV export TypeError.", url="https://github.com/acme/demo/issues/3", verified_duplicate=True)
    result = analyze_issue(issue, [candidate])
    assert result.route is Route.DUPLICATE_REVIEW
    assert result.related_issues[0].relation is Relation.CONFIRMED_DUPLICATE
    assert "issue-3" in result.citation_ids


def test_matching_title_without_candidate_version_is_only_possibly_related():
    issue = bug("Version: 1.2\nOS: Windows\nSteps: click CSV\nExpected: download\nActual: TypeError")
    candidate = Evidence(id="issue-3", kind="issue", repository="acme/demo", title=issue.title, excerpt="CSV export failed on Windows", url="https://github.com/acme/demo/issues/3")

    result = analyze_issue(issue, [candidate])

    assert result.possibly_related[0].relation is Relation.POSSIBLY_RELATED


def test_same_version_and_generic_title_cannot_confirm_duplicate_without_explicit_marker():
    issue = Issue(owner="acme", repo="demo", number=8, title="Crash on save", body="Version: 2.0\nOS: Linux\nSteps: save OAuth state\nExpected: saved\nActual: OAuth state error", url="https://github.com/acme/demo/issues/8")
    candidate = Evidence(id="issue-3", kind="issue", repository="acme/demo", title="Crash on save", excerpt="Version 2.0 on Linux. Database timeout while saving a report.", url="https://github.com/acme/demo/issues/3")

    result = analyze_issue(issue, [candidate])

    assert result.possibly_related[0].relation is Relation.POSSIBLY_RELATED


def test_negated_duplicate_text_is_not_structured_confirmation():
    issue = bug("Version: 1.2\nOS: Windows\nSteps: click CSV\nExpected: download\nActual: TypeError")
    candidate = Evidence(id="issue-3", kind="issue", repository="acme/demo", title=issue.title, excerpt="Version 1.2 on Windows. This is not a duplicate of the CSV issue.", url="https://github.com/acme/demo/issues/3")

    result = analyze_issue(issue, [candidate])

    assert result.possibly_related[0].relation is Relation.POSSIBLY_RELATED


def test_question_routes_to_document_help_when_doc_found():
    issue = Issue(owner="a", repo="b", number=4, title="How do I configure SSO?", body="Where is the setting?", url="https://github.com/a/b/issues/4")
    doc = Evidence(id="doc-1", kind="document", repository="a/b", title="SSO guide", excerpt="Open Settings and select SSO.", url="https://github.com/a/b/blob/main/SSO.md")
    result = analyze_issue(issue, [doc])
    assert result.route is Route.DOCS_HELP
    assert result.citation_ids == ["doc-1"]


def test_weak_keyword_overlap_is_not_reported_as_related():
    issue = bug("Version: 1.2\nOS: Windows\nSteps: click CSV\nExpected: download\nActual: TypeError")
    candidate = Evidence(id="issue-61", kind="issue", repository="acme/demo", title="PDF export is slow on Linux", excerpt="PDF generation takes one minute", url="https://github.com/acme/demo/issues/61")
    result = analyze_issue(issue, [candidate])
    assert result.related_issues == []
