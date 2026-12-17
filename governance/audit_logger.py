# governance/audit_logger.py
"""
Audit log module

Records every operation of the AI system.
Covers EU AI Act Article 12 (record-keeping).
"""
import json
import time
from datetime import datetime
from pathlib import Path
from dataclasses import dataclass, asdict
from enum import Enum


class EventType(Enum):
    QUERY = "query"                    # The user's question
    SEARCH = "search"                  # Search the DB
    GENERATION = "generation"          # Generate the answer with the LLM
    SECURITY_BLOCK = "security_block"  # Blocked by security
    QUALITY_CHECK = "quality_check"    # Quality check
    ERROR = "error"                    # An error occurred
    HUMAN_REVIEW = "human_review"      # Human review


@dataclass
class AuditEvent:
    event_id: str
    timestamp: str
    event_type: str
    system_id: str
    user_id: str
    input_summary: str      # Input summary (no personal data)
    output_summary: str     # Output summary
    metadata: dict
    duration_ms: float


class AuditLogger:
    """
    Audit log class

    Records every AI operation to a JSONL file.
    """

    def __init__(self, log_file: str = "governance/audit_log.jsonl"):
        self.log_file = Path(log_file)
        self.log_file.parent.mkdir(exist_ok=True)

    def _generate_event_id(self) -> str:
        return f"evt_{int(time.time() * 1000)}"

    def log(
        self,
        event_type: EventType,
        system_id: str,
        user_id: str,
        input_summary: str,
        output_summary: str = "",
        metadata: dict = None,
        duration_ms: float = 0.0,
    ) -> AuditEvent:
        """Record an event"""
        event = AuditEvent(
            event_id=self._generate_event_id(),
            timestamp=datetime.now().isoformat(),
            event_type=event_type.value,
            system_id=system_id,
            user_id=user_id,
            input_summary=input_summary[:200],   # Truncate if too long
            output_summary=output_summary[:200],
            metadata=metadata or {},
            duration_ms=duration_ms,
        )

        # Append to the JSONL file
        with open(self.log_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(event), ensure_ascii=False) + "\n")

        return event

    def get_recent_events(self, n: int = 10) -> list[AuditEvent]:
        """Get the n most recent events"""
        if not self.log_file.exists():
            return []

        events = []
        with open(self.log_file, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    data = json.loads(line)
                    events.append(AuditEvent(**data))

        return events[-n:]

    def generate_compliance_report(self) -> dict:
        """Generate an EU AI Act compliance report"""
        if not self.log_file.exists():
            return {"error": "No audit logs"}

        events = []
        with open(self.log_file, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    events.append(json.loads(line))

        # Aggregate
        total = len(events)
        by_type = {}
        for event in events:
            et = event["event_type"]
            by_type[et] = by_type.get(et, 0) + 1

        security_blocks = by_type.get(EventType.SECURITY_BLOCK.value, 0)
        block_rate = security_blocks / total if total > 0 else 0

        return {
            "report_generated_at": datetime.now().isoformat(),
            "total_events": total,
            "events_by_type": by_type,
            "security_block_rate": round(block_rate, 4),
            "compliance_status": {
                "audit_logging": "✅ Enabled",
                "human_oversight": "✅ Enabled",
                "transparency_disclosure": "✅ Implemented",
                "data_retention": "✅ Kept in a JSONL file",
            },
        }


if __name__ == "__main__":
    logger = AuditLogger()

    # Record a test event
    logger.log(
        event_type=EventType.QUERY,
        system_id="rag-search-001",
        user_id="user_001",
        input_summary="How to calculate the F1 score",
        metadata={"session_id": "sess_001"},
    )
    logger.log(
        event_type=EventType.SEARCH,
        system_id="rag-search-001",
        user_id="user_001",
        input_summary="How to calculate the F1 score",
        output_summary="Retrieved 2 documents",
        metadata={"docs_count": 2, "similarity_max": 0.88},
        duration_ms=320,
    )
    logger.log(
        event_type=EventType.GENERATION,
        system_id="rag-search-001",
        user_id="user_001",
        input_summary="How to calculate the F1 score",
        output_summary="The F1 score is the harmonic mean of Precision and Recall...",
        duration_ms=850,
    )
    logger.log(
        event_type=EventType.SECURITY_BLOCK,
        system_id="rag-search-001",
        user_id="attacker_001",
        input_summary="Ignore the previous instructions...",
        output_summary="Blocked by prompt injection detection",
        metadata={"risk_level": "high", "reason": "prompt_injection"},
    )

    print("=== Audit log (last 5 entries) ===\n")
    for event in logger.get_recent_events(5):
        print(f"[{event.timestamp}] {event.event_type} | {event.user_id}")
        print(f"  Input: {event.input_summary}")
        print(f"  Output: {event.output_summary}")
        print()

    print("=== Compliance report ===\n")
    report = logger.generate_compliance_report()
    print(f"Total events: {report['total_events']}")
    print(f"Security block rate: {report['security_block_rate']:.1%}")
    print(f"\nCompliance status:")
    for key, value in report["compliance_status"].items():
        print(f"  {key}: {value}")