"""MongoDB repository layer for transcripts, details, decisions & escalations."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Optional
from uuid import uuid4

from app.db.queries import (
    build_customer_transcript_filter,
    build_human_escalations_filter,
    build_visit_decision_logs_filter,
)
from app.schemas.call import CallSession
from app.schemas.details import RepairDetails


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class CallTranscriptRepository:
    """MongoDB `call_transcripts` collection repository."""

    def __init__(self, db: Any) -> None:
        self.collection = db["call_transcripts"]

    def save_transcript(self, session: CallSession) -> str:
        """Persist a CallSession transcript document."""
        doc = {
            "call_id": session.call_id,
            "customer_id": session.customer_id,
            "visit_id": session.visit_id,
            "selected_language": (
                session.selected_language.value if session.selected_language else None
            ),
            "conversation_history": [
                entry.model_dump(mode="json") for entry in session.conversation_history
            ],
            "call_status": session.call_status.value,
            "timestamp": session.ended_at or session.started_at or _utc_now(),
        }
        self.collection.replace_one({"call_id": session.call_id}, doc, upsert=True)
        return session.call_id

    def find_by_customer(self, customer_id: str) -> list[dict[str, Any]]:
        """Retrieve all call transcripts for a customer."""
        return list(self.collection.find(build_customer_transcript_filter(customer_id)))


class ExtractedDetailsRepository:
    """MongoDB `extracted_details` collection repository."""

    def __init__(self, db: Any) -> None:
        self.collection = db["extracted_details"]

    def save_extracted_details(
        self,
        *,
        customer_id: str,
        visit_id: Optional[str],
        details: RepairDetails,
        call_id: Optional[str] = None,
    ) -> str:
        """Persist structured Detail Agent output."""
        doc = {
            "call_id": call_id,
            "customer_id": customer_id,
            "visit_id": visit_id,
            "extracted_appliance_problem": details.appliance_problem,
            "address_landmark": details.address_landmark,
            "preferred_time_slot": details.preferred_time_slot,
            "clarification_status": {
                "needs_clarification": details.needs_clarification,
                "missing_fields": list(details.missing_fields),
                "clarification_reason": details.clarification_reason,
            },
            "intent_revision": {
                "revised_choice": (
                    details.intent_revision.value if details.intent_revision else None
                ),
                "revision_reason": details.revision_reason,
            },
            "extraction_timestamp": _utc_now(),
        }
        self.collection.insert_one(doc)
        return f"{customer_id}:{visit_id}"

    def find_by_visit(self, visit_id: str) -> list[dict[str, Any]]:
        """Retrieve extracted details documents for a visit."""
        return list(self.collection.find({"visit_id": visit_id}))


class AgentDecisionLogRepository:
    """MongoDB `agent_decision_logs` collection repository."""

    def __init__(self, db: Any) -> None:
        self.collection = db["agent_decision_logs"]

    def save_decision_log(
        self,
        *,
        visit_id: Optional[str],
        customer_id: str,
        agent_name: str,
        decision_status: str,
        decision_reason: str,
        payload: dict[str, Any],
        decision_id: Optional[str] = None,
    ) -> str:
        """Persist an agent decision log document."""
        doc_id = decision_id or f"DEC-{uuid4().hex[:10].upper()}"
        doc = {
            "decision_id": doc_id,
            "visit_id": visit_id,
            "customer_id": customer_id,
            "agent_name": agent_name,
            "decision_status": decision_status,
            "decision_reason": decision_reason,
            "payload": payload,
            "timestamp": _utc_now(),
        }
        self.collection.insert_one(doc)
        return doc_id

    def find_by_visit(self, visit_id: str) -> list[dict[str, Any]]:
        """Find decision logs for a particular visit."""
        return list(self.collection.find(build_visit_decision_logs_filter(visit_id)))


class HumanEscalationRepository:
    """MongoDB `human_escalations` collection repository."""

    def __init__(self, db: Any) -> None:
        self.collection = db["human_escalations"]

    def save_escalation(
        self,
        *,
        customer_id: str,
        visit_id: Optional[str],
        source_agent: str,
        escalation_reason: str,
        context: dict[str, Any],
        escalation_status: str = "open",
        escalation_id: Optional[str] = None,
    ) -> str:
        """Persist a human escalation document."""
        esc_id = escalation_id or f"ESC-{uuid4().hex[:10].upper()}"
        doc = {
            "escalation_id": esc_id,
            "customer_id": customer_id,
            "visit_id": visit_id,
            "source_agent": source_agent,
            "escalation_reason": escalation_reason,
            "context": context,
            "escalation_status": escalation_status,
            "created_at": _utc_now(),
        }
        self.collection.insert_one(doc)
        return esc_id

    def find_all(self, escalation_status: Optional[str] = None) -> list[dict[str, Any]]:
        """Query all human escalation cases, optionally filtered by status."""
        return list(
            self.collection.find(build_human_escalations_filter(escalation_status))
        )
