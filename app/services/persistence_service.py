"""Persistence service coordinating PostgreSQL and MongoDB repositories."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from sqlalchemy.orm import Session, sessionmaker

from app.repositories.mongo_repos import (
    AgentDecisionLogRepository,
    CallTranscriptRepository,
    ExtractedDetailsRepository,
    HumanEscalationRepository,
)
from app.repositories.postgres_repos import (
    CallResponseRepository,
    CustomerRepository,
    FinalScheduleRepository,
    VisitRepository,
)
from app.schemas.call import CallSession
from app.schemas.customer import Customer
from app.schemas.decision import ScheduleDecision
from app.schemas.details import DetailAgentResult
from app.schemas.knowledge import KnowledgeAgentResult


@dataclass
class PersistenceOutcome:
    """Reports independent PostgreSQL and MongoDB persistence results."""

    postgres_ok: bool = True
    mongo_ok: bool = True
    errors: list[str] = field(default_factory=list)

    @property
    def fully_persisted(self) -> bool:
        """Return True only when both PostgreSQL and MongoDB operations succeeded."""
        return self.postgres_ok and self.mongo_ok and not self.errors


class PersistenceService:
    """Coordinates structured PostgreSQL and document MongoDB persistence."""

    def __init__(
        self,
        pg_session_factory: sessionmaker[Session],
        mongo_db: Any,
    ) -> None:
        self._pg_session_factory = pg_session_factory
        self._mongo_db = mongo_db

    def persist_call_outcome(
        self, customer: Customer, call_session: CallSession
    ) -> PersistenceOutcome:
        """Persist Calling Agent outcome to PostgreSQL and transcript to MongoDB."""
        outcome = PersistenceOutcome()

        try:
            with self._pg_session_factory() as session:
                CustomerRepository(session).upsert(customer)
                CallResponseRepository(session).save_call_session(call_session)
                session.commit()
        except Exception as exc:
            outcome.postgres_ok = False
            outcome.errors.append(f"PostgreSQL call persistence failed: {exc}")

        try:
            CallTranscriptRepository(self._mongo_db).save_transcript(call_session)
        except Exception as exc:
            outcome.mongo_ok = False
            outcome.errors.append(f"MongoDB transcript persistence failed: {exc}")

        return outcome

    def persist_detail_extraction(
        self,
        result: DetailAgentResult,
        call_id: Optional[str] = None,
    ) -> PersistenceOutcome:
        """Persist Detail Agent extracted details to PostgreSQL and MongoDB."""
        outcome = PersistenceOutcome()
        state = result.state
        details = result.repair_details

        try:
            with self._pg_session_factory() as session:
                if state.visit_id:
                    VisitRepository(session).update_repair_details(
                        visit_id=state.visit_id,
                        repair_problem=details.appliance_problem,
                        address_landmark=details.address_landmark,
                    )
                session.commit()
        except Exception as exc:
            outcome.postgres_ok = False
            outcome.errors.append(f"PostgreSQL detail update failed: {exc}")

        try:
            ExtractedDetailsRepository(self._mongo_db).save_extracted_details(
                customer_id=state.customer_id,
                visit_id=state.visit_id,
                details=details,
                call_id=call_id,
            )
        except Exception as exc:
            outcome.mongo_ok = False
            outcome.errors.append(f"MongoDB extracted_details failed: {exc}")

        return outcome

    def persist_knowledge_escalation(
        self,
        result: KnowledgeAgentResult,
        *,
        customer_id: str,
        visit_id: Optional[str] = None,
    ) -> PersistenceOutcome:
        """Persist Knowledge Agent human escalation to MongoDB."""
        outcome = PersistenceOutcome(postgres_ok=True, mongo_ok=True)
        if not result.requires_human:
            return outcome

        try:
            HumanEscalationRepository(self._mongo_db).save_escalation(
                customer_id=customer_id,
                visit_id=visit_id,
                source_agent="knowledge_agent",
                escalation_reason=result.escalation_reason
                or "Knowledge base insufficient.",
                context={
                    "question": result.question,
                    "answer": result.answer,
                    "sources": result.sources,
                },
            )
        except Exception as exc:
            outcome.mongo_ok = False
            outcome.errors.append(f"MongoDB human_escalation failed: {exc}")

        return outcome

    def persist_schedule_decision(
        self, decision: ScheduleDecision
    ) -> PersistenceOutcome:
        """Persist final schedule to PostgreSQL and decision/escalation logs to MongoDB.

        Partial failures (e.g. PostgreSQL commits but MongoDB fails) are explicitly
        recorded on the returned PersistenceOutcome rather than silently ignored.
        """
        outcome = PersistenceOutcome()

        try:
            with self._pg_session_factory() as session:
                FinalScheduleRepository(session).save_schedule_decision(decision)
                session.commit()
        except Exception as exc:
            outcome.postgres_ok = False
            outcome.errors.append(f"PostgreSQL schedule persistence failed: {exc}")
            return outcome

        try:
            decision_repo = AgentDecisionLogRepository(self._mongo_db)
            escalation_repo = HumanEscalationRepository(self._mongo_db)

            for schedule in decision.technician_schedules.values():
                for assignment in schedule.assignments:
                    decision_repo.save_decision_log(
                        visit_id=assignment.visit_id,
                        customer_id=assignment.customer_id,
                        agent_name="decision_agent",
                        decision_status=assignment.allocation_status.value,
                        decision_reason=assignment.decision_reason,
                        payload=assignment.model_dump(mode="json"),
                    )

            for esc in decision.escalations:
                escalation_repo.save_escalation(
                    customer_id=esc.customer_id,
                    visit_id=esc.visit_id,
                    source_agent=esc.source,
                    escalation_reason=esc.reason,
                    context={"appointment_date": decision.appointment_date.isoformat()},
                )
        except Exception as exc:
            outcome.mongo_ok = False
            outcome.errors.append(f"MongoDB decision/escalation logging failed: {exc}")

        return outcome
