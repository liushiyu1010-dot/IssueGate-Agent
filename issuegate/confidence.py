from issuegate.domain import ConfidenceBreakdown


def calculate_confidence(
    classification: float,
    completeness: float,
    evidence_relevance: float,
    code_localization: float,
    constraint_satisfaction: float,
) -> ConfidenceBreakdown:
    return ConfidenceBreakdown(
        classification=classification,
        completeness=completeness,
        evidence_relevance=evidence_relevance,
        code_localization=code_localization,
        constraint_satisfaction=constraint_satisfaction,
    )
