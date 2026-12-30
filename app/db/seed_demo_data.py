"""Idempotent demo database seeding for PostgreSQL and MongoDB.

Populates interconnected demo records across both databases without deleting or
overwriting unrelated production/user data.

Usage:
    python -m app.db.seed_demo_data
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from typing import Any, Optional
from zoneinfo import ZoneInfo

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import settings
from app.db.mongo import create_mongo_client, ensure_mongo_indexes, get_mongo_database
from app.db.postgres import create_db_engine, create_session_factory, init_db
from app.db.postgres_models import (
    CallResponseORM,
    FinalScheduleORM,
    VisitORM,
    WaitingListOutreachAttemptORM,
)
from app.db.seed import seed_database
from app.repositories.mongo_repos import (
    AgentDecisionLogRepository,
    CallTranscriptRepository,
    ExtractedDetailsRepository,
    HumanEscalationRepository,
)
from app.repositories.postgres_repos import (
    BackfillRepository,
    CallResponseRepository,
    CustomerRepository,
    FinalScheduleRepository,
    VisitRepository,
    WaitingListRepository,
)
from app.schemas import (
    AllocationStatus,
    ApplianceType,
    BackfillAttempt,
    BookingStatus,
    CallEventType,
    CallLogEntry,
    CallSession,
    CallStatus,
    ConfirmationStatus,
    CustomerChoice,
    Language,
    RepairDetails,
    ScheduleDecision,
    ScheduledAssignment,
    TechnicianSchedule,
    TimeSlot,
    Visit,
    WaitingListStatus,
)
from app.utils.data_loader import load_all_datasets


@dataclass
class DemoSeedReport:
    """Reports independent PostgreSQL and MongoDB demo seeding outcomes."""

    postgres_ok: bool = False
    mongo_ok: bool = False
    postgres_counts: dict[str, int] = field(default_factory=dict)
    mongo_counts: dict[str, int] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)


def _demo_timestamps(service_date: date) -> tuple[datetime, datetime]:
    tz = ZoneInfo(settings.timezone)
    start = datetime(service_date.year, service_date.month, service_date.day, 10, 0, tzinfo=tz)
    return start, start + timedelta(minutes=2)


def _build_demo_call_sessions(service_date: date) -> list[CallSession]:
    """Build realistic CallSession records covering all 10 demo scenarios."""
    t0, t1 = _demo_timestamps(service_date)

    def _entry(
        call_id: str,
        cust_id: str,
        visit_id: str,
        ev: CallEventType,
        status: CallStatus,
        lang: Optional[Language] = Language.ENGLISH,
        c_in: Optional[str] = None,
        s_out: Optional[str] = None,
    ) -> CallLogEntry:
        return CallLogEntry(
            call_id=call_id,
            customer_id=cust_id,
            visit_id=visit_id,
            timestamp=t0,
            event_type=ev,
            customer_input=c_in,
            system_response=s_out,
            selected_language=lang,
            call_status=status,
        )

    return [
        # 1. Invalid IVR input (pressed 7) then confirmed (VIS-001)
        CallSession(
            call_id="DEMO-CALL-001",
            customer_id="CUST-001",
            visit_id="VIS-001",
            selected_language=Language.ENGLISH,
            call_status=CallStatus.COMPLETED,
            customer_choice=CustomerChoice.CONFIRM,
            invalid_attempts=1,
            started_at=t0,
            ended_at=t1,
            conversation_history=[
                _entry("DEMO-CALL-001", "CUST-001", "VIS-001", CallEventType.GREETING_PLAYED, CallStatus.IN_PROGRESS, None, None, "For Hindi, press 1. For English, press 2."),
                _entry("DEMO-CALL-001", "CUST-001", "VIS-001", CallEventType.INVALID_LANGUAGE_KEY, CallStatus.IN_PROGRESS, None, "7", "Invalid selection. For Hindi, press 1. For English, press 2."),
                _entry("DEMO-CALL-001", "CUST-001", "VIS-001", CallEventType.LANGUAGE_SELECTED, CallStatus.IN_PROGRESS, Language.ENGLISH, "2", "Press 1 to confirm tomorrow's visit, 2 to cancel, or 3 to reschedule."),
                _entry("DEMO-CALL-001", "CUST-001", "VIS-001", CallEventType.APPOINTMENT_CONFIRMED, CallStatus.COMPLETED, Language.ENGLISH, "1", "Thank you. Your repair appointment for tomorrow is confirmed."),
            ],
        ),
        # 2. Successful confirmation (VIS-002)
        CallSession(
            call_id="DEMO-CALL-002",
            customer_id="CUST-002",
            visit_id="VIS-002",
            selected_language=Language.ENGLISH,
            call_status=CallStatus.COMPLETED,
            customer_choice=CustomerChoice.CONFIRM,
            started_at=t0,
            ended_at=t1,
            conversation_history=[
                _entry("DEMO-CALL-002", "CUST-002", "VIS-002", CallEventType.GREETING_PLAYED, CallStatus.IN_PROGRESS, None, None, "For Hindi, press 1. For English, press 2."),
                _entry("DEMO-CALL-002", "CUST-002", "VIS-002", CallEventType.LANGUAGE_SELECTED, CallStatus.IN_PROGRESS, Language.ENGLISH, "2", "Press 1 to confirm tomorrow's visit, 2 to cancel, or 3 to reschedule."),
                _entry("DEMO-CALL-002", "CUST-002", "VIS-002", CallEventType.APPOINTMENT_CONFIRMED, CallStatus.COMPLETED, Language.ENGLISH, "1", "Thank you. Your repair appointment for tomorrow is confirmed."),
            ],
        ),
        # 3. Ambiguous time ("Come sometime after lunch, maybe.") (VIS-003)
        CallSession(
            call_id="DEMO-CALL-003",
            customer_id="CUST-003",
            visit_id="VIS-003",
            selected_language=Language.ENGLISH,
            call_status=CallStatus.COMPLETED,
            customer_choice=CustomerChoice.CONFIRM,
            started_at=t0,
            ended_at=t1,
            conversation_history=[
                _entry("DEMO-CALL-003", "CUST-003", "VIS-003", CallEventType.APPOINTMENT_CONFIRMED, CallStatus.COMPLETED, Language.ENGLISH, "1", "Thank you. Please share your appliance issue, landmark, and preferred slot."),
            ],
        ),
        # 4. Safety escalation (burning smell) (VIS-004)
        CallSession(
            call_id="DEMO-CALL-004",
            customer_id="CUST-004",
            visit_id="VIS-004",
            selected_language=Language.ENGLISH,
            call_status=CallStatus.COMPLETED,
            customer_choice=CustomerChoice.CONFIRM,
            started_at=t0,
            ended_at=t1,
            conversation_history=[
                _entry("DEMO-CALL-004", "CUST-004", "VIS-004", CallEventType.APPOINTMENT_CONFIRMED, CallStatus.COMPLETED, Language.ENGLISH, "1", "Escalating safety-critical issue to human specialist."),
            ],
        ),
        # 5. Intent revision ("Actually, I will not be home.") (VIS-005)
        CallSession(
            call_id="DEMO-CALL-005",
            customer_id="CUST-005",
            visit_id="VIS-005",
            selected_language=Language.ENGLISH,
            call_status=CallStatus.COMPLETED,
            customer_choice=CustomerChoice.RESCHEDULE,
            started_at=t0,
            ended_at=t1,
            conversation_history=[
                _entry("DEMO-CALL-005", "CUST-005", "VIS-005", CallEventType.APPOINTMENT_CONFIRMED, CallStatus.IN_PROGRESS, Language.ENGLISH, "1", "Thank you. Please share your appliance issue, landmark, and preferred slot."),
                _entry("DEMO-CALL-005", "CUST-005", "VIS-005", CallEventType.RESCHEDULE_REQUESTED, CallStatus.COMPLETED, Language.ENGLISH, "Actually, I will not be home. Please reschedule to 14:00-16:00.", "Reschedule request noted for 14:00-16:00."),
            ],
        ),
        # 6. Unsupported pricing question (VIS-006)
        CallSession(
            call_id="DEMO-CALL-006",
            customer_id="CUST-006",
            visit_id="VIS-006",
            selected_language=Language.ENGLISH,
            call_status=CallStatus.COMPLETED,
            customer_choice=CustomerChoice.CONFIRM,
            started_at=t0,
            ended_at=t1,
            conversation_history=[
                _entry("DEMO-CALL-006", "CUST-006", "VIS-006", CallEventType.APPOINTMENT_CONFIRMED, CallStatus.COMPLETED, Language.ENGLISH, "What is the cost of a water purifier UV lamp replacement?", "Escalating unsupported pricing query to human support."),
            ],
        ),
        # 7. Cancellation (VIS-007 -> triggers waiting-list backfill)
        CallSession(
            call_id="DEMO-CALL-007",
            customer_id="CUST-007",
            visit_id="VIS-007",
            selected_language=Language.ENGLISH,
            call_status=CallStatus.COMPLETED,
            customer_choice=CustomerChoice.CANCEL,
            started_at=t0,
            ended_at=t1,
            conversation_history=[
                _entry("DEMO-CALL-007", "CUST-007", "VIS-007", CallEventType.APPOINTMENT_CANCELLED, CallStatus.COMPLETED, Language.ENGLISH, "2", "Your repair appointment for tomorrow has been cancelled."),
            ],
        ),
        # 8. No answer (VIS-008)
        CallSession(
            call_id="DEMO-CALL-008",
            customer_id="CUST-008",
            visit_id="VIS-008",
            selected_language=None,
            call_status=CallStatus.NO_ANSWER,
            customer_choice=None,
            started_at=t0,
            ended_at=t1,
            failure_reason="Customer did not answer the call.",
            conversation_history=[
                _entry("DEMO-CALL-008", "CUST-008", "VIS-008", CallEventType.CALL_RINGING, CallStatus.IN_PROGRESS, None, None, "Ringing customer..."),
                _entry("DEMO-CALL-008", "CUST-008", "VIS-008", CallEventType.CALL_NO_ANSWER, CallStatus.NO_ANSWER, None, None, "Customer did not answer."),
            ],
        ),
        # 9. Opt-out ("Do not call me again.") (VIS-009)
        CallSession(
            call_id="DEMO-CALL-009",
            customer_id="CUST-009",
            visit_id="VIS-009",
            selected_language=Language.ENGLISH,
            call_status=CallStatus.OPTED_OUT,
            customer_choice=CustomerChoice.OPT_OUT,
            started_at=t0,
            ended_at=t1,
            conversation_history=[
                _entry("DEMO-CALL-009", "CUST-009", "VIS-009", CallEventType.OPT_OUT_REQUESTED, CallStatus.OPTED_OUT, Language.ENGLISH, "Do not call me again.", "You have been opted out of further automated voice calls."),
            ],
        ),
        # 10. Unavailable slot requested (VIS-010)
        CallSession(
            call_id="DEMO-CALL-010",
            customer_id="CUST-010",
            visit_id="VIS-010",
            selected_language=Language.ENGLISH,
            call_status=CallStatus.COMPLETED,
            customer_choice=CustomerChoice.CONFIRM,
            started_at=t0,
            ended_at=t1,
            conversation_history=[
                _entry("DEMO-CALL-010", "CUST-010", "VIS-010", CallEventType.APPOINTMENT_CONFIRMED, CallStatus.COMPLETED, Language.ENGLISH, "1", "The 13:00-15:00 slot is already booked. Please choose an alternate slot."),
            ],
        ),
        # 11. Waiting-list backfill replacement call (CUST-101 -> VIS-BF-VIS-007-CUST-101)
        CallSession(
            call_id="DEMO-CALL-101",
            customer_id="CUST-101",
            visit_id="VIS-BF-VIS-007-CUST-101",
            selected_language=Language.ENGLISH,
            call_status=CallStatus.COMPLETED,
            customer_choice=CustomerChoice.CONFIRM,
            started_at=t0,
            ended_at=t1,
            conversation_history=[
                _entry("DEMO-CALL-101", "CUST-101", "VIS-BF-VIS-007-CUST-101", CallEventType.GREETING_PLAYED, CallStatus.IN_PROGRESS, Language.ENGLISH, "2", "An appliance repair slot is available tomorrow at 14:00-16:00. Press 1 to accept or 2 to decline."),
                _entry("DEMO-CALL-101", "CUST-101", "VIS-BF-VIS-007-CUST-101", CallEventType.APPOINTMENT_CONFIRMED, CallStatus.COMPLETED, Language.ENGLISH, "1", "Replacement appointment scheduled for 14:00-16:00."),
            ],
        ),
    ]


def seed_demo_postgres(session: Session, service_date: Optional[date] = None) -> dict[str, int]:
    """Idempotently seed PostgreSQL with base datasets, call responses, schedule, and backfill."""
    base_summary = seed_database(session, service_date=service_date)
    effective_service_date = service_date or settings.service_date
    target_date = effective_service_date + timedelta(days=1)
    datasets = load_all_datasets(service_date=effective_service_date)

    cust_repo = CustomerRepository(session)
    visit_repo = VisitRepository(session)
    call_repo = CallResponseRepository(session)
    sched_repo = FinalScheduleRepository(session)
    wl_repo = WaitingListRepository(session)
    bf_repo = BackfillRepository(session)

    # Mark CUST-009 opted out consistently with DEMO-CALL-009
    cust_009 = cust_repo.get("CUST-009")
    if cust_009 is not None and not cust_009.contact_preferences.voice_call_opt_out:
        cust_repo.upsert(
            cust_009.model_copy(
                update={
                    "contact_preferences": cust_009.contact_preferences.model_copy(
                        update={"voice_call_opt_out": True}
                    )
                }
            )
        )

    # Synchronize visit statuses and assigned technicians for scheduled demo visits
    visit_updates: dict[str, dict[str, Any]] = {
        "VIS-001": {"booking_status": BookingStatus.CONFIRMED, "confirmation_status": ConfirmationStatus.CONFIRMED, "technician_id": "TECH-001"},
        "VIS-002": {"booking_status": BookingStatus.CONFIRMED, "confirmation_status": ConfirmationStatus.CONFIRMED, "technician_id": "TECH-002"},
        "VIS-005": {"booking_status": BookingStatus.RESCHEDULED, "confirmation_status": ConfirmationStatus.RESCHEDULE_REQUESTED, "technician_id": "TECH-003"},
        "VIS-007": {"booking_status": BookingStatus.CANCELLED, "confirmation_status": ConfirmationStatus.DECLINED, "technician_id": None},
        "VIS-008": {"booking_status": BookingStatus.SCHEDULED, "confirmation_status": ConfirmationStatus.UNREACHABLE, "technician_id": None},
    }
    for v in datasets.visits:
        if v.visit_id in visit_updates:
            visit_repo.upsert(v.model_copy(update=visit_updates[v.visit_id]))

    # Idempotent replacement visit VIS-BF-VIS-007-CUST-101
    rep_visit = Visit(
        visit_id="VIS-BF-VIS-007-CUST-101",
        customer_id="CUST-101",
        appointment_date=target_date,
        preferred_slot=TimeSlot.AFTERNOON,
        technician_id="TECH-002",
        appliance_type=ApplianceType.DISHWASHER,
        booking_status=BookingStatus.CONFIRMED,
        confirmation_status=ConfirmationStatus.CONFIRMED,
        replaces_visit_id="VIS-007",
    )
    if not bf_repo.has_replacement_for_visit("VIS-007"):
        visit_repo.upsert(rep_visit)
    wl_repo.update_status("CUST-101", WaitingListStatus.SCHEDULED)

    # Persist CallSessions -> call_responses
    sessions = _build_demo_call_sessions(effective_service_date)
    for cs in sessions:
        call_repo.save_call_session(cs)

    # Persist FinalSchedule (only non-overlapping valid assignments)
    decision = ScheduleDecision(
        appointment_date=target_date,
        technician_schedules={
            "TECH-001": TechnicianSchedule(
                technician_id="TECH-001",
                technician_name="Rajesh Kumar",
                assignments=[
                    ScheduledAssignment(
                        visit_id="VIS-001",
                        customer_id="CUST-001",
                        technician_id="TECH-001",
                        appointment_date=target_date,
                        time_slot=TimeSlot.MORNING_LATE,
                        appliance_type=ApplianceType.AIR_CONDITIONER,
                        allocation_status=AllocationStatus.SCHEDULED,
                        decision_reason="Confirmed AC visit assigned to nearest eligible technician TECH-001.",
                        distance_km=0.76,
                    )
                ],
            ),
            "TECH-002": TechnicianSchedule(
                technician_id="TECH-002",
                technician_name="Suresh Yadav",
                assignments=[
                    ScheduledAssignment(
                        visit_id="VIS-002",
                        customer_id="CUST-002",
                        technician_id="TECH-002",
                        appointment_date=target_date,
                        time_slot=TimeSlot.MORNING_LATE,
                        appliance_type=ApplianceType.WASHING_MACHINE,
                        allocation_status=AllocationStatus.SCHEDULED,
                        decision_reason="Confirmed washing_machine visit assigned to nearest eligible technician TECH-002.",
                        distance_km=0.24,
                    ),
                    ScheduledAssignment(
                        visit_id="VIS-BF-VIS-007-CUST-101",
                        customer_id="CUST-101",
                        technician_id="TECH-002",
                        appointment_date=target_date,
                        time_slot=TimeSlot.AFTERNOON,
                        appliance_type=ApplianceType.DISHWASHER,
                        allocation_status=AllocationStatus.WAITING_LIST_ASSIGNED,
                        decision_reason="FIFO waiting-list replacement for cancelled VIS-007 assigned to TECH-002.",
                        distance_km=4.41,
                    ),
                ],
            ),
            "TECH-003": TechnicianSchedule(
                technician_id="TECH-003",
                technician_name="Manoj Pillai",
                assignments=[
                    ScheduledAssignment(
                        visit_id="VIS-005",
                        customer_id="CUST-005",
                        technician_id="TECH-003",
                        appointment_date=target_date,
                        time_slot=TimeSlot.AFTERNOON,
                        appliance_type=ApplianceType.MICROWAVE,
                        allocation_status=AllocationStatus.RESCHEDULED,
                        decision_reason="Intent-revised microwave visit rescheduled to 14:00-16:00 with TECH-003.",
                        distance_km=8.65,
                    )
                ],
            ),
        },
        validation_passed=True,
    )
    sched_repo.save_schedule_decision(decision)

    # Record idempotent waiting-list outreach attempt
    t0, _ = _demo_timestamps(effective_service_date)
    bf_repo.record_attempt(
        BackfillAttempt(
            attempt_id="DEMO-BFA-101",
            original_visit_id="VIS-007",
            customer_id="CUST-101",
            queue_position=1,
            call_id="DEMO-CALL-101",
            outcome="scheduled",
            reason="CUST-101 accepted vacant 14:00-16:00 slot replacing VIS-007.",
            replacement_visit_id="VIS-BF-VIS-007-CUST-101",
            timestamp=t0,
        )
    )
    session.commit()

    return {
        "customers": base_summary.customers_seeded,
        "technicians": base_summary.technicians_seeded,
        "visits": len(session.scalars(select(VisitORM)).all()),
        "waiting_list": base_summary.waiting_list_seeded,
        "call_responses": len(session.scalars(select(CallResponseORM)).all()),
        "final_schedule": len(session.scalars(select(FinalScheduleORM)).all()),
        "outreach_attempts": len(session.scalars(select(WaitingListOutreachAttemptORM)).all()),
    }


def seed_demo_mongodb(db: Any, service_date: Optional[date] = None) -> dict[str, int]:
    """Idempotently seed MongoDB collections for all 10 demo scenarios."""
    effective_service_date = service_date or settings.service_date
    transcript_repo = CallTranscriptRepository(db)
    details_repo = ExtractedDetailsRepository(db)
    decision_repo = AgentDecisionLogRepository(db)
    esc_repo = HumanEscalationRepository(db)

    for cs in _build_demo_call_sessions(effective_service_date):
        transcript_repo.save_transcript(cs)

    extracted_specs: list[tuple[str, str, str, RepairDetails]] = [
        (
            "DEMO-CALL-001",
            "CUST-001",
            "VIS-001",
            RepairDetails(
                appliance_type=ApplianceType.AIR_CONDITIONER,
                appliance_problem="AC cooling weak",
                address_landmark="Near Indiranagar Metro",
                preferred_time_slot="11:00-13:00",
            ),
        ),
        (
            "DEMO-CALL-002",
            "CUST-002",
            "VIS-002",
            RepairDetails(
                appliance_type=ApplianceType.WASHING_MACHINE,
                appliance_problem="Washing machine making loud spin noise",
                address_landmark="Near Metro Station, Koramangala",
                preferred_time_slot="11:00-13:00",
            ),
        ),
        (
            "DEMO-CALL-003",
            "CUST-003",
            "VIS-003",
            RepairDetails(
                appliance_type=ApplianceType.REFRIGERATOR,
                appliance_problem="Refrigerator not cooling",
                address_landmark="Near ITPL Gate",
                preferred_time_slot=None,
                needs_clarification=True,
                missing_fields=["preferred_time_slot"],
                clarification_reason="Customer gave vague time ('Come sometime after lunch, maybe.'); awaiting specific slot.",
            ),
        ),
        (
            "DEMO-CALL-004",
            "CUST-004",
            "VIS-004",
            RepairDetails(
                appliance_type=ApplianceType.TELEVISION,
                appliance_problem="Television emitting a burning smell",
                address_landmark="Near Malleswaram Circle",
                preferred_time_slot="09:00-11:00",
            ),
        ),
        (
            "DEMO-CALL-005",
            "CUST-005",
            "VIS-005",
            RepairDetails(
                appliance_type=ApplianceType.MICROWAVE,
                appliance_problem="Microwave not heating",
                address_landmark="Near HSR BDA Complex",
                preferred_time_slot="14:00-16:00",
                intent_revision=CustomerChoice.RESCHEDULE,
                revision_reason="Customer stated 'Actually, I will not be home.' and requested 14:00-16:00.",
            ),
        ),
        (
            "DEMO-CALL-101",
            "CUST-101",
            "VIS-BF-VIS-007-CUST-101",
            RepairDetails(
                appliance_type=ApplianceType.DISHWASHER,
                appliance_problem="Dishwasher not draining water",
                address_landmark="Near 100ft Road, Indiranagar",
                preferred_time_slot="14:00-16:00",
                available_on_appointment_date=True,
            ),
        ),
    ]
    for call_id, cust_id, visit_id, details in extracted_specs:
        if db["extracted_details"].find_one({"call_id": call_id, "visit_id": visit_id}) is None:
            details_repo.save_extracted_details(
                customer_id=cust_id,
                visit_id=visit_id,
                details=details,
                call_id=call_id,
            )

    decision_specs: list[dict[str, Any]] = [
        {
            "decision_id": "DEMO-DEC-001",
            "visit_id": "VIS-001",
            "customer_id": "CUST-001",
            "agent_name": "decision_agent",
            "decision_status": "scheduled",
            "decision_reason": "Recovered after 1 invalid IVR attempt (pressed 7); assigned TECH-001 at 11:00-13:00.",
            "payload": {"technician_id": "TECH-001", "slot": "11:00-13:00", "invalid_attempts": 1},
        },
        {
            "decision_id": "DEMO-DEC-002",
            "visit_id": "VIS-002",
            "customer_id": "CUST-002",
            "agent_name": "decision_agent",
            "decision_status": "scheduled",
            "decision_reason": "Confirmed washing_machine visit assigned to nearest eligible technician TECH-002.",
            "payload": {"technician_id": "TECH-002", "slot": "11:00-13:00"},
        },
        {
            "decision_id": "DEMO-DEC-003",
            "visit_id": "VIS-003",
            "customer_id": "CUST-003",
            "agent_name": "detail_agent",
            "decision_status": "pending_details",
            "decision_reason": "Ambiguous time ('Come sometime after lunch, maybe.'); cross-question issued, not safety-escalated.",
            "payload": {"missing_fields": ["preferred_time_slot"]},
        },
        {
            "decision_id": "DEMO-DEC-005",
            "visit_id": "VIS-005",
            "customer_id": "CUST-005",
            "agent_name": "decision_agent",
            "decision_status": "rescheduled",
            "decision_reason": "Intent revision from confirm to reschedule ('Actually, I will not be home.'); assigned TECH-003 at 14:00-16:00.",
            "payload": {"technician_id": "TECH-003", "slot": "14:00-16:00", "intent_revised": True},
        },
        {
            "decision_id": "DEMO-DEC-010",
            "visit_id": "VIS-010",
            "customer_id": "CUST-010",
            "agent_name": "decision_agent",
            "decision_status": "slot_unavailable",
            "decision_reason": "Requested 13:00-15:00 is unavailable/booked for washing_machine (TECH-002); alternate slots offered.",
            "payload": {"requested_slot": "13:00-15:00", "available_alternates": ["09:00-11:00", "14:00-16:00"]},
        },
        {
            "decision_id": "DEMO-DEC-101",
            "visit_id": "VIS-BF-VIS-007-CUST-101",
            "customer_id": "CUST-101",
            "agent_name": "backfill_coordinator",
            "decision_status": "replacement_scheduled",
            "decision_reason": "Waiting-list customer CUST-101 replaced cancelled VIS-007 with TECH-002 at 14:00-16:00.",
            "payload": {"replaces_visit_id": "VIS-007", "technician_id": "TECH-002", "slot": "14:00-16:00"},
        },
    ]
    for spec in decision_specs:
        if db["agent_decision_logs"].find_one({"decision_id": spec["decision_id"]}) is None:
            decision_repo.save_decision_log(**spec)

    escalation_specs: list[dict[str, Any]] = [
        {
            "escalation_id": "DEMO-ESC-001",
            "customer_id": "CUST-004",
            "visit_id": "VIS-004",
            "source_agent": "decision_agent",
            "escalation_reason": "Safety-critical issue reported ('burning smell') from television; requires human review.",
            "context": {"call_id": "DEMO-CALL-004", "safety_keyword": "burning smell"},
            "escalation_status": "open",
        },
        {
            "escalation_id": "DEMO-ESC-002",
            "customer_id": "CUST-006",
            "visit_id": "VIS-006",
            "source_agent": "knowledge_agent",
            "escalation_reason": "Unsupported pricing question: Water purifier UV lamp replacement cost is not in price_list.md.",
            "context": {"call_id": "DEMO-CALL-006", "question": "What is the cost of a water purifier UV lamp replacement?"},
            "escalation_status": "open",
        },
    ]
    for esc in escalation_specs:
        if db["human_escalations"].find_one({"escalation_id": esc["escalation_id"]}) is None:
            esc_repo.save_escalation(**esc)

    return {
        "call_transcripts": db["call_transcripts"].count_documents({}),
        "extracted_details": db["extracted_details"].count_documents({}),
        "agent_decision_logs": db["agent_decision_logs"].count_documents({}),
        "human_escalations": db["human_escalations"].count_documents({}),
    }


def seed_all_demo_data(service_date: Optional[date] = None) -> DemoSeedReport:
    """Seed both PostgreSQL and MongoDB safely and report independent status."""
    report = DemoSeedReport()

    engine = None
    try:
        engine = create_db_engine()
        init_db(engine)
        factory = create_session_factory(engine)
        with factory() as session:
            report.postgres_counts = seed_demo_postgres(session, service_date=service_date)
        report.postgres_ok = True
    except Exception as exc:
        report.errors.append(f"PostgreSQL demo seeding failed: {exc}")
    finally:
        if engine is not None:
            engine.dispose()

    client = None
    try:
        client = create_mongo_client()
        db = get_mongo_database(client)
        ensure_mongo_indexes(db)
        report.mongo_counts = seed_demo_mongodb(db, service_date=service_date)
        report.mongo_ok = True
    except Exception as exc:
        report.errors.append(f"MongoDB demo seeding failed: {exc}")
    finally:
        if client is not None:
            client.close()

    return report


def main() -> None:
    report = seed_all_demo_data()
    print(f"PostgreSQL seeded={report.postgres_ok}: {report.postgres_counts}")
    print(f"MongoDB seeded={report.mongo_ok}: {report.mongo_counts}")
    if report.errors:
        print("Errors:", "; ".join(report.errors))


if __name__ == "__main__":
    main()
