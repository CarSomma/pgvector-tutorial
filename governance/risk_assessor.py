# governance/risk_assessor.py
"""
Risk assessment module

Quantitatively assesses the risks of AI systems.
Follows the EU AI Act's risk-based approach.
"""
from dataclasses import dataclass
from datetime import datetime


@dataclass
class RiskAssessment:
    system_id: str
    assessed_at: str
    scores: dict[str, float]   # Score for each risk item (0.0–1.0)
    overall_risk: float        # Overall risk score
    risk_level: str            # low / medium / high / critical
    mitigations: list[str]     # Recommended mitigations
    next_review: str           # Next review date


# ── Risk assessment checklist ────────────────────────────────
RISK_CRITERIA = {
    "data_privacy": {
        "name": "Data privacy",
        "description": "Does it handle personal or confidential data?",
        "weight": 0.25,
    },
    "decision_impact": {
        "name": "Impact on decision-making",
        "description": "Does it affect important human decisions?",
        "weight": 0.25,
    },
    "autonomy": {
        "name": "Autonomy",
        "description": "Does it act autonomously without human involvement?",
        "weight": 0.20,
    },
    "bias_risk": {
        "name": "Bias risk",
        "description": "Is there a risk of discrimination or bias?",
        "weight": 0.15,
    },
    "explainability": {
        "name": "Explainability",
        "description": "Can it explain why it answered that way? (lower = higher risk)",
        "weight": 0.15,
    },
}


def assess_risk(
    system_id: str,
    data_privacy: float = 0.1,       # 0.0=none 1.0=high risk
    decision_impact: float = 0.2,
    autonomy: float = 0.3,
    bias_risk: float = 0.1,
    explainability: float = 0.7,     # 0.0=not explainable 1.0=fully explainable
) -> RiskAssessment:
    """
    Run a risk assessment

    Args:
        system_id: ID of the system to assess
        data_privacy: data privacy risk (0.0–1.0)
        decision_impact: impact on decision-making (0.0–1.0)
        autonomy: autonomy (0.0–1.0)
        bias_risk: bias risk (0.0–1.0)
        explainability: explainability (higher = safer)

    Returns:
        RiskAssessment
    """
    scores = {
        "data_privacy": data_privacy,
        "decision_impact": decision_impact,
        "autonomy": autonomy,
        "bias_risk": bias_risk,
        "explainability": 1.0 - explainability,  # Explainability is inverted (higher = safer)
    }

    # Compute the risk score as a weighted average
    overall_risk = sum(
        scores[key] * RISK_CRITERIA[key]["weight"]
        for key in scores
    )

    # Determine the risk level
    if overall_risk < 0.2:
        risk_level = "low"
    elif overall_risk < 0.4:
        risk_level = "medium"
    elif overall_risk < 0.7:
        risk_level = "high"
    else:
        risk_level = "critical"

    # Generate recommended mitigations
    mitigations = []
    if scores["data_privacy"] > 0.5:
        mitigations.append("Implement masking and anonymization of personal data")
    if scores["decision_impact"] > 0.5:
        mitigations.append("Always include human review for important decisions")
    if scores["autonomy"] > 0.5:
        mitigations.append("Limit the scope of autonomous execution and add human approval steps")
    if scores["bias_risk"] > 0.3:
        mitigations.append("Check training data for bias and ensure diversity")
    if scores["explainability"] > 0.5:
        mitigations.append("Always show the basis of the answer (referenced documents)")
    if not mitigations:
        mitigations.append("The current risk level is acceptable. Continue regular reviews.")

    # Next review date (set according to the risk level)
    from datetime import timedelta
    days = {"low": 180, "medium": 90, "high": 30, "critical": 7}
    next_review = (datetime.now() + timedelta(days=days[risk_level])).strftime("%Y-%m-%d")

    return RiskAssessment(
        system_id=system_id,
        assessed_at=datetime.now().isoformat(),
        scores=scores,
        overall_risk=round(overall_risk, 3),
        risk_level=risk_level,
        mitigations=mitigations,
        next_review=next_review,
    )


if __name__ == "__main__":
    print("=== RAG system risk assessment ===\n")

    assessment = assess_risk(
        system_id="rag-search-001",
        data_privacy=0.1,       # Does not handle personal data
        decision_impact=0.2,    # Reference information only; humans make the final decision
        autonomy=0.3,           # Partly autonomous, but a human checks
        bias_risk=0.1,          # Technical documents only; low bias
        explainability=0.8,     # Can show the referenced documents
    )

    print(f"System ID: {assessment.system_id}")
    print(f"Overall risk score: {assessment.overall_risk}")
    print(f"Risk level: {assessment.risk_level.upper()}")
    print(f"\nScores per item:")
    for key, score in assessment.scores.items():
        name = RISK_CRITERIA[key]["name"]
        print(f"  {name}: {score:.2f}")
    print(f"\nRecommended mitigations:")
    for mitigation in assessment.mitigations:
        print(f"  - {mitigation}")
    print(f"\nNext review: {assessment.next_review}")