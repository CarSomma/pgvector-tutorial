# governance/ai_registry.py
"""
AI system registry

Central register of the AI systems used in the organization.
Serves as the basis for the technical documentation required by EU AI Act Annex IV.
"""
import json
from datetime import datetime
from pathlib import Path
from dataclasses import dataclass, asdict
from enum import Enum


class RiskLevel(Enum):
    UNACCEPTABLE = "prohibited"    # Forbidden
    HIGH = "high_risk"             # High risk
    LIMITED = "limited_risk"       # Limited risk
    MINIMAL = "minimal_risk"       # Minimal risk


class SystemStatus(Enum):
    ACTIVE = "active"
    TESTING = "testing"
    DEPRECATED = "deprecated"


@dataclass
class AISystem:
    """Registry entry for an AI system"""
    system_id: str
    name: str
    description: str
    purpose: str                   # Purpose (for whom and for what)
    risk_level: str                # RiskLevel values
    status: str                    # SystemStatus values
    model: str                     # AI model used
    data_sources: list[str]        # Data sources used
    owner: str                     # Owner
    human_oversight: bool          # Whether there is human oversight
    eu_ai_act_category: str        # EU AI Act classification
    registered_at: str
    last_reviewed: str


# ── Registry definition ──────────────────────────────────────
REGISTRY = {
    "rag-search-001": AISystem(
        system_id="rag-search-001",
        name="pgvector RAG search system",
        description="Document search and answer generation system using pgvector and Gemini Embedding",
        purpose="Search and Q&A over technical documentation for engineers. Internal use only.",
        risk_level=RiskLevel.LIMITED.value,
        status=SystemStatus.ACTIVE.value,
        model="gemini-2.5-flash + gemini-embedding-001",
        data_sources=["pgvector (internal document DB)"],
        owner="Hiroki Kameyama",
        human_oversight=True,
        eu_ai_act_category="Limited Risk - Chatbot (Article 50 transparency obligations apply)",
        registered_at="2026-06-01",
        last_reviewed=datetime.now().strftime("%Y-%m-%d"),
    ),
    "multiagent-001": AISystem(
        system_id="multiagent-001",
        name="Multi-agent search system",
        description="Cooperating system of orchestrator + search worker + quality-check worker",
        purpose="Generating high-quality answers to complex technical questions. Internal use only.",
        risk_level=RiskLevel.LIMITED.value,
        status=SystemStatus.TESTING.value,
        model="gemini-2.5-flash (multiple agents)",
        data_sources=["pgvector (internal document DB)"],
        owner="Hiroki Kameyama",
        human_oversight=True,
        eu_ai_act_category="Limited Risk - Chatbot (Article 50 transparency obligations apply)",
        registered_at="2026-06-25",
        last_reviewed=datetime.now().strftime("%Y-%m-%d"),
    ),
}


def get_system(system_id: str) -> AISystem | None:
    return REGISTRY.get(system_id)


def list_systems(risk_level: str = None, status: str = None) -> list[AISystem]:
    systems = list(REGISTRY.values())
    if risk_level:
        systems = [s for s in systems if s.risk_level == risk_level]
    if status:
        systems = [s for s in systems if s.status == status]
    return systems


def generate_inventory_report() -> dict:
    """Generate the registry report (EU AI Act compliant)"""
    systems = list(REGISTRY.values())
    return {
        "generated_at": datetime.now().isoformat(),
        "total_systems": len(systems),
        "by_risk_level": {
            level.value: sum(1 for s in systems if s.risk_level == level.value)
            for level in RiskLevel
        },
        "by_status": {
            status.value: sum(1 for s in systems if s.status == status.value)
            for status in SystemStatus
        },
        "systems": [asdict(s) for s in systems],
    }


if __name__ == "__main__":
    print("=== AI system registry ===\n")
    for system in list_systems():
        print(f"[{system.system_id}] {system.name}")
        print(f"  Purpose: {system.purpose}")
        print(f"  Risk: {system.risk_level}")
        print(f"  Status: {system.status}")
        print(f"  EU AI Act: {system.eu_ai_act_category}")
        print(f"  Human oversight: {'yes' if system.human_oversight else 'no'}")
        print()

    report = generate_inventory_report()
    print(f"Total systems: {report['total_systems']}")
    print(f"By risk level: {report['by_risk_level']}")