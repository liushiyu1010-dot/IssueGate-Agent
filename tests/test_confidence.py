import pytest

from issuegate.confidence import calculate_confidence


def test_total_is_derived_from_verified_components():
    result = calculate_confidence(0.9, 0.8, 1.0, 1.0, 1.0)
    assert result.total == pytest.approx(0.94)


def test_confidence_changes_with_evidence_and_code_quality():
    weak = calculate_confidence(0.6, 0.5, 0.2, 0.0, 0.5)
    strong = calculate_confidence(0.9, 0.9, 0.9, 1.0, 1.0)
    assert strong.total > weak.total
