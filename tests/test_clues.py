from issuegate.clues import TechnicalClues, extract_clues, merge_clues


def test_extracts_existing_technical_evidence():
    clues = extract_clues(
        "perf O(tasks^2)",
        "libs/langgraph/pregel/_runner.py:131 scans self.done; run pytest tests/test_runner.py -q",
    )
    assert clues.paths == ["libs/langgraph/pregel/_runner.py"]
    assert "self.done" in clues.symbols
    assert "pytest tests/test_runner.py -q" in clues.commands
    assert clues.benchmarks


def test_feature_proposal_does_not_require_bug_fields():
    clues = extract_clues("Could durable memory be supported?", "Add an optional adapter.", category="feature")
    assert clues.missing_bug_fields == []
    assert clues.proposal_points


def test_model_clues_can_add_but_not_delete_rule_facts():
    rules = TechnicalClues(paths=["src/a.py"], symbols=["run"])
    model = TechnicalClues(paths=["src/b.py"], symbols=[])
    merged = merge_clues(rules, model)
    assert merged.paths == ["src/a.py", "src/b.py"]
    assert merged.symbols == ["run"]
