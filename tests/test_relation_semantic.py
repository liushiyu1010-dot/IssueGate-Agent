from issuegate.domain import Evidence, Issue, Relation, Route
from issuegate.heuristics import analyze_issue


def _issue(title="Export crashes with TypeError", body="Version: 1.2\nOS: Windows\nSteps: click CSV\nExpected: download\nActual: TypeError"):
    return Issue(owner="acme", repo="demo", number=8, title=title, body=body, url="https://github.com/acme/demo/issues/8")


def _candidate(id_, title, excerpt, *, semantic=None, method="hybrid", verified=False, kind="issue"):
    return Evidence(
        id=id_, kind=kind, repository="acme/demo", title=title, excerpt=excerpt,
        url=f"https://github.com/acme/demo/issues/{id_.split('-')[-1]}",
        similarity_score=semantic, retrieval_method=method if semantic is not None else None,
        embedding_model="bge-m3" if semantic is not None else None,
        verified_duplicate=verified,
    )


def test_lexical_high_semantic_high_is_possibly_related():
    issue = _issue()
    candidate = _candidate("issue-3", "Export crashes with TypeError", "CSV export TypeError on Windows", semantic=0.8)
    result = analyze_issue(issue, [candidate])
    assert result.possibly_related
    assert result.possibly_related[0].relation is Relation.POSSIBLY_RELATED


def test_lexical_low_semantic_high_paraphrase_is_semantic_rescue():
    issue = _issue("Program hangs when saving data to file", "Version: 1.2\nOS: Windows\nSteps: save\nExpected: saved\nActual: freezes")
    # Low lexical overlap, but semantically the same bug (save/export crash).
    candidate = _candidate("issue-20", "CSV export throws an exception", "Generating the spreadsheet causes the app to crash", semantic=0.72)
    result = analyze_issue(issue, [candidate])
    assert result.possibly_related
    rel = result.possibly_related[0]
    assert rel.relation is Relation.POSSIBLY_RELATED
    assert rel.semantic_rescue is True
    assert rel.semantic_similarity is not None
    assert rel.lexical_similarity < 0.35


def test_lexical_low_semantic_low_is_unrelated():
    issue = _issue("Export crashes with TypeError", "Version: 1.2\nOS: Windows\nSteps: CSV\nExpected: download\nActual: TypeError")
    candidate = _candidate("issue-61", "PDF export is slow", "PDF generation takes one minute", semantic=0.2)
    result = analyze_issue(issue, [candidate])
    assert result.related_issues == []


def test_lexical_high_semantic_low_hard_negative_is_not_upgraded():
    # Keywords similar (lexical high) but semantically unrelated (semantic low);
    # without a verified_duplicate marker it must stay possibly_related.
    issue = _issue()
    candidate = _candidate("issue-3", "Export crashes with TypeError", "CSV export TypeError", semantic=0.2)
    result = analyze_issue(issue, [candidate])
    assert result.possibly_related[0].relation is Relation.POSSIBLY_RELATED
    assert result.possibly_related[0].semantic_rescue is False


def test_semantic_high_but_non_issue_kind_is_not_a_duplicate():
    issue = _issue()
    doc = _candidate("doc-1", "CSV export guide", "How to export CSV files", semantic=0.99, kind="document")
    result = analyze_issue(issue, [doc])
    assert result.related_issues == []


def test_verified_duplicate_marker_produces_confirmed():
    issue = _issue()
    candidate = _candidate("issue-3", "Export crashes with TypeError", "Version 1.2 on Windows. CSV export TypeError.", semantic=0.8, verified=True)
    result = analyze_issue(issue, [candidate])
    assert result.related_issues[0].relation is Relation.CONFIRMED_DUPLICATE
    assert result.route is Route.DUPLICATE_REVIEW


def test_semantic_0_99_without_marker_cannot_confirm_duplicate():
    # Product red line: even perfect semantic similarity never produces
    # confirmed_duplicate without the explicit verified_duplicate marker.
    issue = _issue("Program hangs when saving data to file", "Version: 1.2\nOS: Windows\nSteps: save\nExpected: saved\nActual: freezes")
    candidate = _candidate("issue-20", "CSV export throws an exception", "Saving the spreadsheet crashes the app", semantic=0.99, verified=False)
    result = analyze_issue(issue, [candidate])
    assert result.related_issues == []
    assert result.possibly_related[0].relation is Relation.POSSIBLY_RELATED


def test_disable_semantic_relation_param():
    issue = _issue("Program hangs when saving data to file", "Version: 1.2\nOS: Windows\nSteps: save\nExpected: saved\nActual: freezes")
    candidate = _candidate("issue-20", "CSV export throws an exception", "Generating the spreadsheet causes the app to crash", semantic=0.72)
    result = analyze_issue(issue, [candidate], semantic_relation_enabled=False)
    # With semantic relation disabled, the semantic signal is ignored and the
    # low-lexical candidate is no longer surfaced.
    assert result.related_issues == []
