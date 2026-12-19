from issuegate.agentic import decide_next, evaluate_evidence, query_rewrite, required_evidence_types
from issuegate.clues import TechnicalClues
from issuegate.domain import Evidence


def _ev(id_, kind, sim=None, path=None, symbol=None, excerpt=""):
    return Evidence(
        id=id_,
        kind=kind,
        title=id_,
        excerpt=excerpt or id_,
        url=f"https://github.com/a/b/issues/{id_.split('-')[-1]}",
        repository="a/b",
        similarity_score=sim,
        path=path,
        symbol=symbol,
    )


def test_required_evidence_types_by_category():
    assert required_evidence_types("question") == {"document"}
    assert required_evidence_types("bug") == {"code", "issue"}
    assert required_evidence_types("feature") == {"issue", "document"}


def test_evaluate_question_with_relevant_doc_is_sufficient():
    evidence = [_ev("doc-1", "document", sim=0.7)]
    verdict = evaluate_evidence(
        category="question", clues=TechnicalClues(), evidence=evidence,
        replan_count=0, tool_calls=1, elapsed_ms=0, max_elapsed_ms=45000,
    )
    assert verdict["sufficient"] is True
    assert verdict["stop_reason"] == "sufficient_evidence"


def test_evaluate_bug_with_code_matching_clues_is_sufficient():
    evidence = [_ev("code-1", "code", path="src/run.py")]
    verdict = evaluate_evidence(
        category="bug", clues=TechnicalClues(paths=["src/run.py"]), evidence=evidence,
        replan_count=0, tool_calls=1, elapsed_ms=0, max_elapsed_ms=45000,
    )
    assert verdict["sufficient"] is True


def test_evaluate_insufficient_hits_replan_limit():
    verdict = evaluate_evidence(
        category="bug", clues=TechnicalClues(), evidence=[],
        replan_count=2, tool_calls=4, elapsed_ms=0, max_elapsed_ms=45000,
    )
    assert verdict["sufficient"] is False
    assert verdict["stop_reason"] == "replan_limit"
    assert verdict["should_continue"] is False


def test_evaluate_insufficient_hits_budget_exhausted():
    verdict = evaluate_evidence(
        category="bug", clues=TechnicalClues(), evidence=[],
        replan_count=0, tool_calls=6, elapsed_ms=0, max_elapsed_ms=45000,
    )
    assert verdict["stop_reason"] == "budget_exhausted"


def test_evaluate_insufficient_can_continue():
    verdict = evaluate_evidence(
        category="bug", clues=TechnicalClues(), evidence=[],
        replan_count=0, tool_calls=2, elapsed_ms=0, max_elapsed_ms=45000,
    )
    assert verdict["sufficient"] is False
    assert verdict["stop_reason"] is None
    assert verdict["should_continue"] is True


def test_evaluate_bug_with_code_is_coding_sufficient():
    evidence = [_ev("code-1", "code", path="src/run.py")]
    verdict = evaluate_evidence(
        category="bug", clues=TechnicalClues(paths=["src/run.py"]), evidence=evidence,
        replan_count=0, tool_calls=2, elapsed_ms=0, max_elapsed_ms=45000,
    )
    assert verdict["sufficient"] is True
    assert verdict["sufficient_for_resolution"] is True
    assert verdict["sufficient_for_coding"] is True
    assert verdict["recommended_next_action"] == "prepare_implementation_plan"
    assert "code" not in verdict["missing_evidence"]


def test_evaluate_feature_with_issue_but_no_code_is_not_coding_sufficient():
    # feature-32076-style: issue evidence satisfies resolution, but there is no
    # code evidence, so the agent is NOT cleared to produce an implementation plan.
    evidence = [_ev("issue-1", "issue", sim=0.5)]
    verdict = evaluate_evidence(
        category="feature", clues=TechnicalClues(), evidence=evidence,
        replan_count=0, tool_calls=3, elapsed_ms=0, max_elapsed_ms=45000,
    )
    assert verdict["sufficient"] is True
    assert verdict["sufficient_for_resolution"] is True
    assert verdict["sufficient_for_coding"] is False
    assert verdict["recommended_next_action"] == "review_related_issue"


def test_evaluate_question_doc_is_resolution_only():
    evidence = [_ev("doc-1", "document", sim=0.7)]
    verdict = evaluate_evidence(
        category="question", clues=TechnicalClues(), evidence=evidence,
        replan_count=0, tool_calls=1, elapsed_ms=0, max_elapsed_ms=45000,
    )
    assert verdict["sufficient"] is True
    assert verdict["sufficient_for_coding"] is False
    assert verdict["recommended_next_action"] == "answer_from_docs"


def test_evaluate_insufficient_reports_missing_evidence():
    verdict = evaluate_evidence(
        category="bug", clues=TechnicalClues(), evidence=[],
        replan_count=2, tool_calls=4, elapsed_ms=0, max_elapsed_ms=45000,
    )
    assert verdict["sufficient_for_coding"] is False
    assert "code" in verdict["missing_evidence"]
    assert verdict["recommended_next_action"] == "request_more_info"


def _assess(category, evidence, clues=None, replan_count=0, tool_calls=1):
    return evaluate_evidence(
        category=category, clues=clues or TechnicalClues(), evidence=evidence,
        replan_count=replan_count, tool_calls=tool_calls, elapsed_ms=0, max_elapsed_ms=45000,
    )


def test_decide_next_continues_with_inspect_code_when_code_missing():
    assessment = _assess("bug", [], tool_calls=2)
    decision = decide_next(assessment=assessment, category="bug", replan_count=0, tool_calls=2)
    assert decision.decision == "continue"
    assert decision.next_action == "inspect_code"
    assert "code" in decision.missing_evidence


def test_decide_next_fast_exit_docs_help():
    # Fast Exit: a question with relevant docs stops immediately, no replan.
    assessment = _assess("question", [_ev("doc-1", "document", sim=0.7)])
    decision = decide_next(assessment=assessment, category="question", replan_count=0, tool_calls=1)
    assert decision.decision == "stop"
    assert decision.final_action == "docs_help"


def test_decide_next_stops_for_coding_when_code_sufficient():
    assessment = _assess("bug", [_ev("code-1", "code", path="src/run.py")], clues=TechnicalClues(paths=["src/run.py"]))
    decision = decide_next(assessment=assessment, category="bug", replan_count=0, tool_calls=2)
    assert decision.decision == "stop"
    assert decision.final_action == "ready_for_coding"


def test_decide_next_stops_on_replan_limit():
    assessment = _assess("bug", [], replan_count=2, tool_calls=4)
    decision = decide_next(assessment=assessment, category="bug", replan_count=2, tool_calls=4)
    assert decision.decision == "stop"
    assert decision.final_action == "needs_info"
    assert "replan_limit" in decision.reason


def test_decide_next_records_full_budget_state():
    assessment = _assess("bug", [], tool_calls=2)
    decision = decide_next(
        assessment=assessment, category="bug", replan_count=1, tool_calls=2,
        llm_calls=1, max_llm_calls=4, retrieved_chunks=8, max_retrieved_chunks=40,
    )
    assert decision.decision == "continue"
    assert decision.budget_state["tool_calls_used"] == 2
    assert decision.budget_state["replans_used"] == 1
    assert decision.budget_state["llm_calls_used"] == 1
    assert decision.budget_state["retrieved_chunks_used"] == 8
    assert decision.budget_state["llm_calls_remaining"] == 3
    assert decision.budget_state["retrieved_chunks_remaining"] == 32


def test_query_rewrite_adds_clue_tokens():
    clues = TechnicalClues(symbols=["export_csv"], versions=["1.2.3"])
    rewritten = query_rewrite("crash when saving", clues, "bug", [])
    assert "export_csv" in rewritten


def test_query_rewrite_adds_cn_en_synonyms():
    rewritten = query_rewrite("导出崩溃", TechnicalClues(), "bug", [])
    assert "export" in rewritten or "crash" in rewritten


def test_query_rewrite_avoids_already_tried_tokens():
    clues = TechnicalClues(symbols=["export_csv"])
    first = query_rewrite("crash", clues, "bug", [])
    second = query_rewrite("crash", clues, "bug", [first])
    assert "export_csv" not in second
