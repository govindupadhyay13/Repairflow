"""Automated tests for Level 5 DecisionAgent scheduling & conflict validation."""

from __future__ import annotations

from datetime import date, timedelta

import pytest

from app.agents import DecisionAgent, validate_schedule
from app.schemas import (
    AllocationStatus,
    ApplianceType,
    BookingStatus,
    CallSession,
    CallStatus,
    ConfirmationStatus,
    ContactPreferences,
    Customer,
    CustomerChoice,
    CustomerInteractionInput,
    DetailAgentResult,
    KnowledgeAgentResult,
    Location,
    RepairDetails,
    RepairState,
    ScheduleDecision,
    ScheduledAssignment,
    Technician,
    TechnicianSchedule,
    TimeSlot,
    Visit,
    WaitingListEntry,
    WaitingListStatus,
    Weekday,
    WorkingHours,
)

# 2026-12-31 is a Thursday
TARGET_DATE = date(2026, 12, 31)


def _loc(address: str, lat: float, lon: float) -> Location:
    return Location(address=address, latitude=lat, longitude=lon)


def _customer(cid: str, name: str, lat: float, lon: float) -> Customer:
    return Customer(
        customer_id=cid,
        name=name,
        phone="+919811234501",
        location=_loc(f"{name} Area, Bengaluru", lat, lon),
        contact_preferences=ContactPreferences(voice_call_opt_out=False),
    )


def _tech(
    tid: str,
    name: str,
    skills: list[ApplianceType],
    slots: list[TimeSlot],
    lat: float = 12.9716,
    lon: float = 77.6412,
    start: str = "09:00",
    end: str = "20:00",
    days: list[Weekday] | None = None,
) -> Technician:
    return Technician(
        technician_id=tid,
        name=name,
        base_location=_loc(f"{name} Base", lat, lon),
        skills=skills,
        available_slots=slots,
        working_hours=WorkingHours(
            start_time=start,
            end_time=end,
            working_days=days
            or [Weekday.MON, Weekday.TUE, Weekday.WED, Weekday.THU, Weekday.FRI, Weekday.SAT],
        ),
    )


def _visit(
    vid: str,
    cid: str,
    appliance: ApplianceType,
    slot: TimeSlot,
    booking: BookingStatus = BookingStatus.CONFIRMED,
    confirmation: ConfirmationStatus = ConfirmationStatus.CONFIRMED,
    tech_id: str | None = None,
) -> Visit:
    return Visit(
        visit_id=vid,
        customer_id=cid,
        appointment_date=TARGET_DATE,
        preferred_slot=slot,
        technician_id=tech_id,
        appliance_type=appliance,
        booking_status=booking,
        confirmation_status=confirmation,
    )


def _waiting(cid: str, pos: int, lat: float = 12.97, lon: float = 77.64) -> WaitingListEntry:
    return WaitingListEntry(
        customer_id=cid,
        name=f"Wait {cid}",
        phone="+919820111221",
        location=_loc("Bengaluru", lat, lon),
        queue_position=pos,
        waiting_status=WaitingListStatus.WAITING,
    )


def test_normal_allocation_of_confirmed_appointments() -> None:
    """1. Confirmed visits are allocated to eligible technicians with valid schedule."""
    c1 = _customer("CUST-1", "Aarav", 12.9784, 77.6408)
    t1 = _tech("TECH-1", "Rajesh", [ApplianceType.AIR_CONDITIONER], [TimeSlot.MORNING_LATE])
    v1 = _visit("VIS-1", "CUST-1", ApplianceType.AIR_CONDITIONER, TimeSlot.MORNING_LATE)

    decision = DecisionAgent().generate_schedule([c1], [v1], [t1], [])

    assert decision.validation_passed is True
    assignments = decision.technician_schedules["TECH-1"].assignments
    assert len(assignments) == 1
    assert assignments[0].visit_id == "VIS-1"
    assert assignments[0].allocation_status == AllocationStatus.SCHEDULED


def test_cancellation_creates_available_capacity() -> None:
    """2. Cancelled visit frees its pre-assigned technician slot."""
    c1 = _customer("CUST-1", "Aarav", 12.9784, 77.6408)
    t1 = _tech("TECH-1", "Rajesh", [ApplianceType.REFRIGERATOR], [])
    v1 = _visit(
        "VIS-1",
        "CUST-1",
        ApplianceType.REFRIGERATOR,
        TimeSlot.MORNING_LATE,
        booking=BookingStatus.CANCELLED,
        confirmation=ConfirmationStatus.DECLINED,
        tech_id="TECH-1",
    )

    decision = DecisionAgent().generate_schedule([c1], [v1], [t1], [])

    assert TimeSlot.MORNING_LATE in decision.technician_schedules["TECH-1"].remaining_available_slots
    assert decision.unassigned_visits[0].allocation_status == AllocationStatus.CANCELLED


def test_waiting_list_fills_freed_slot() -> None:
    """3. Eligible waiting-list customer fills a slot freed by cancellation."""
    c1 = _customer("CUST-1", "Aarav", 12.9784, 77.6408)
    t1 = _tech("TECH-1", "Rajesh", [ApplianceType.REFRIGERATOR], [])
    v1 = _visit(
        "VIS-1",
        "CUST-1",
        ApplianceType.REFRIGERATOR,
        TimeSlot.MORNING_LATE,
        booking=BookingStatus.CANCELLED,
        confirmation=ConfirmationStatus.DECLINED,
        tech_id="TECH-1",
    )
    w1 = _waiting("CUST-101", pos=1)
    interactions = {
        "CUST-101": CustomerInteractionInput(
            customer_id="CUST-101",
            appliance_type=ApplianceType.REFRIGERATOR,
            requested_slot=TimeSlot.MORNING_LATE,
        )
    }

    decision = DecisionAgent().generate_schedule([c1], [v1], [t1], [w1], interactions)

    assert decision.validation_passed is True
    assert decision.waiting_list_outcomes[0].allocation_status == AllocationStatus.WAITING_LIST_ASSIGNED
    assert decision.waiting_list_outcomes[0].assigned_technician_id == "TECH-1"
    assert decision.waiting_list_outcomes[0].assigned_slot == TimeSlot.MORNING_LATE


def test_fifo_waiting_list_behaviour() -> None:
    """4. Earlier FIFO queue_position gets the single available slot first."""
    t1 = _tech("TECH-1", "Rajesh", [ApplianceType.AIR_CONDITIONER], [TimeSlot.EVENING_LATE])
    w1 = _waiting("CUST-101", pos=1, lat=12.80, lon=77.50)  # farther, but position 1
    w2 = _waiting("CUST-102", pos=2, lat=12.97, lon=77.64)  # closer, but position 2
    interactions = {
        "CUST-101": CustomerInteractionInput(
            customer_id="CUST-101",
            appliance_type=ApplianceType.AIR_CONDITIONER,
            requested_slot=TimeSlot.EVENING_LATE,
        ),
        "CUST-102": CustomerInteractionInput(
            customer_id="CUST-102",
            appliance_type=ApplianceType.AIR_CONDITIONER,
            requested_slot=TimeSlot.EVENING_LATE,
        ),
    }

    decision = DecisionAgent().generate_schedule([], [], [t1], [w2, w1], interactions)

    assert decision.waiting_list_outcomes[0].customer_id == "CUST-101"
    assert decision.waiting_list_outcomes[0].allocation_status == AllocationStatus.WAITING_LIST_ASSIGNED
    assert decision.waiting_list_outcomes[1].customer_id == "CUST-102"
    assert decision.waiting_list_outcomes[1].allocation_status == AllocationStatus.UNASSIGNED


def test_technician_skill_mismatch() -> None:
    """5. Technician without required skill is not assigned."""
    c1 = _customer("CUST-1", "Aarav", 12.9784, 77.6408)
    t1 = _tech("TECH-1", "Rajesh", [ApplianceType.TELEVISION], [TimeSlot.MORNING_LATE])
    v1 = _visit("VIS-1", "CUST-1", ApplianceType.DISHWASHER, TimeSlot.MORNING_LATE)

    decision = DecisionAgent().generate_schedule([c1], [v1], [t1], [])

    assert decision.technician_schedules["TECH-1"].assignments == []
    assert decision.unassigned_visits[0].allocation_status == AllocationStatus.HUMAN_ESCALATION


def test_technician_unavailable_during_requested_time() -> None:
    """6. Technician unavailable in requested slot or outside working hours is skipped."""
    c1 = _customer("CUST-1", "Aarav", 12.9784, 77.6408)
    t1 = _tech(
        "TECH-1",
        "Rajesh",
        [ApplianceType.WASHING_MACHINE],
        [TimeSlot.EVENING_LATE],
        end="18:00",  # EVENING_LATE is 18:00-20:00, outside shift
    )
    v1 = _visit("VIS-1", "CUST-1", ApplianceType.WASHING_MACHINE, TimeSlot.EVENING_LATE)

    decision = DecisionAgent().generate_schedule([c1], [v1], [t1], [])

    assert decision.technician_schedules["TECH-1"].assignments == []
    assert len(decision.escalations) == 1


def test_two_appointments_competing_for_same_slot() -> None:
    """7. Only one of two competing visits gets the single slot; second escalates."""
    c1 = _customer("CUST-1", "Aarav", 12.9784, 77.6408)
    c2 = _customer("CUST-2", "Priya", 12.9352, 77.6245)
    t1 = _tech("TECH-1", "Rajesh", [ApplianceType.AIR_CONDITIONER], [TimeSlot.MORNING_LATE])
    v1 = _visit("VIS-1", "CUST-1", ApplianceType.AIR_CONDITIONER, TimeSlot.MORNING_LATE)
    v2 = _visit("VIS-2", "CUST-2", ApplianceType.AIR_CONDITIONER, TimeSlot.MORNING_LATE)

    decision = DecisionAgent().generate_schedule([c1, c2], [v1, v2], [t1], [])

    assert decision.validation_passed is True
    assert len(decision.technician_schedules["TECH-1"].assignments) == 1
    assert len(decision.unassigned_visits) == 1


def test_prevention_of_technician_double_booking() -> None:
    """8. Overlapping slots (11:00-13:00 and 13:00-15:00 with buffer) are prevented and flagged."""
    c1 = _customer("CUST-1", "Aarav", 12.9784, 77.6408)
    c2 = _customer("CUST-2", "Priya", 12.9352, 77.6245)
    t1 = _tech(
        "TECH-1",
        "Rajesh",
        [ApplianceType.AIR_CONDITIONER],
        [TimeSlot.MORNING_LATE, TimeSlot.MIDDAY],
    )
    v1 = _visit("VIS-1", "CUST-1", ApplianceType.AIR_CONDITIONER, TimeSlot.MORNING_LATE)
    v2 = _visit("VIS-2", "CUST-2", ApplianceType.AIR_CONDITIONER, TimeSlot.MIDDAY)

    decision = DecisionAgent(travel_buffer_minutes=30).generate_schedule(
        [c1, c2], [v1, v2], [t1], []
    )
    assert decision.validation_passed is True
    assert len(decision.technician_schedules["TECH-1"].assignments) == 1

    # Also verify validate_schedule catches an artificially double-booked schedule
    bad_decision = ScheduleDecision(
        appointment_date=TARGET_DATE,
        technician_schedules={
            "TECH-1": TechnicianSchedule(
                technician_id="TECH-1",
                technician_name="Rajesh",
                assignments=[
                    ScheduledAssignment(
                        visit_id="VIS-1",
                        customer_id="CUST-1",
                        technician_id="TECH-1",
                        appointment_date=TARGET_DATE,
                        time_slot=TimeSlot.MORNING_LATE,
                        appliance_type=ApplianceType.AIR_CONDITIONER,
                        allocation_status=AllocationStatus.SCHEDULED,
                        decision_reason="Test",
                    ),
                    ScheduledAssignment(
                        visit_id="VIS-2",
                        customer_id="CUST-2",
                        technician_id="TECH-1",
                        appointment_date=TARGET_DATE,
                        time_slot=TimeSlot.MORNING_LATE,
                        appliance_type=ApplianceType.AIR_CONDITIONER,
                        allocation_status=AllocationStatus.SCHEDULED,
                        decision_reason="Test",
                    ),
                ],
            )
        },
    )
    errors = validate_schedule(bad_decision, [t1])
    assert len(errors) >= 1


def test_rescheduling_request() -> None:
    """9. Reschedule request allocates a compatible new slot with RESCHEDULED status."""
    c1 = _customer("CUST-1", "Aarav", 12.9784, 77.6408)
    t1 = _tech("TECH-1", "Rajesh", [ApplianceType.MICROWAVE], [TimeSlot.EVENING_EARLY])
    v1 = _visit(
        "VIS-1",
        "CUST-1",
        ApplianceType.MICROWAVE,
        TimeSlot.MORNING_EARLY,
        booking=BookingStatus.RESCHEDULED,
        confirmation=ConfirmationStatus.RESCHEDULE_REQUESTED,
    )
    interactions = {
        "VIS-1": CustomerInteractionInput(
            customer_id="CUST-1",
            visit_id="VIS-1",
            requested_slot=TimeSlot.EVENING_EARLY,
        )
    }

    decision = DecisionAgent().generate_schedule([c1], [v1], [t1], [], interactions)

    assert decision.validation_passed is True
    assigned = decision.technician_schedules["TECH-1"].assignments[0]
    assert assigned.allocation_status == AllocationStatus.RESCHEDULED
    assert assigned.time_slot == TimeSlot.EVENING_EARLY


def test_no_answer_customer_not_confirmed() -> None:
    """10. No-answer customer is marked NO_ANSWER and not scheduled."""
    c1 = _customer("CUST-1", "Aarav", 12.9784, 77.6408)
    t1 = _tech("TECH-1", "Rajesh", [ApplianceType.AIR_CONDITIONER], [TimeSlot.MORNING_EARLY])
    v1 = _visit(
        "VIS-1",
        "CUST-1",
        ApplianceType.AIR_CONDITIONER,
        TimeSlot.MORNING_EARLY,
        booking=BookingStatus.SCHEDULED,
        confirmation=ConfirmationStatus.UNREACHABLE,
    )
    interactions = {
        "VIS-1": CustomerInteractionInput(
            customer_id="CUST-1",
            visit_id="VIS-1",
            call_session=CallSession(
                call_id="CALL-1",
                customer_id="CUST-1",
                visit_id="VIS-1",
                call_status=CallStatus.NO_ANSWER,
            ),
        )
    }

    decision = DecisionAgent().generate_schedule([c1], [v1], [t1], [], interactions)

    assert decision.technician_schedules["TECH-1"].assignments == []
    assert decision.unassigned_visits[0].allocation_status == AllocationStatus.NO_ANSWER


def test_customer_with_missing_repair_details() -> None:
    """11. Incomplete DetailAgentResult routes visit to PENDING_DETAILS."""
    c1 = _customer("CUST-1", "Aarav", 12.9784, 77.6408)
    t1 = _tech("TECH-1", "Rajesh", [ApplianceType.REFRIGERATOR], [TimeSlot.MORNING_LATE])
    v1 = _visit("VIS-1", "CUST-1", ApplianceType.REFRIGERATOR, TimeSlot.MORNING_LATE)
    incomplete_details = RepairDetails(
        appliance_problem="Fridge not cooling",
        address_landmark=None,
        preferred_time_slot="11:00-13:00",
    )
    interactions = {
        "VIS-1": CustomerInteractionInput(
            customer_id="CUST-1",
            visit_id="VIS-1",
            detail_result=DetailAgentResult(
                state=RepairState(customer_id="CUST-1", visit_id="VIS-1"),
                repair_details=incomplete_details,
                is_complete=False,
            ),
        )
    }

    decision = DecisionAgent().generate_schedule([c1], [v1], [t1], [], interactions)

    assert decision.unassigned_visits[0].allocation_status == AllocationStatus.PENDING_DETAILS
    assert decision.escalations[0].source == "missing_details"


def test_burning_smell_triggers_human_escalation() -> None:
    """12. Safety-critical 'burning smell' triggers immediate human escalation."""
    c1 = _customer("CUST-1", "Aarav", 12.9784, 77.6408)
    t1 = _tech("TECH-1", "Rajesh", [ApplianceType.MICROWAVE], [TimeSlot.MORNING_LATE])
    v1 = _visit("VIS-1", "CUST-1", ApplianceType.MICROWAVE, TimeSlot.MORNING_LATE)
    interactions = {
        "VIS-1": CustomerInteractionInput(
            customer_id="CUST-1",
            visit_id="VIS-1",
            repair_details=RepairDetails(
                appliance_problem="Microwave has a burning smell and sparks",
                address_landmark="Near Park",
                preferred_time_slot="11:00-13:00",
            ),
        )
    }

    decision = DecisionAgent().generate_schedule([c1], [v1], [t1], [], interactions)

    assert decision.technician_schedules["TECH-1"].assignments == []
    assert decision.unassigned_visits[0].allocation_status == AllocationStatus.HUMAN_ESCALATION
    assert decision.escalations[0].source == "safety"


def test_unsupported_knowledge_question_triggers_escalation() -> None:
    """13. KnowledgeAgent requires_human=True escalates the visit."""
    c1 = _customer("CUST-1", "Aarav", 12.9784, 77.6408)
    t1 = _tech("TECH-1", "Rajesh", [ApplianceType.AIR_CONDITIONER], [TimeSlot.MORNING_LATE])
    v1 = _visit("VIS-1", "CUST-1", ApplianceType.AIR_CONDITIONER, TimeSlot.MORNING_LATE)
    interactions = {
        "VIS-1": CustomerInteractionInput(
            customer_id="CUST-1",
            visit_id="VIS-1",
            knowledge_result=KnowledgeAgentResult(
                question="Do you offer 5-year warranty?",
                answer="Escalating to human.",
                answered=False,
                requires_human=True,
                escalation_reason="Extended warranty not in faq.md.",
            ),
        )
    }

    decision = DecisionAgent().generate_schedule([c1], [v1], [t1], [], interactions)

    assert decision.unassigned_visits[0].allocation_status == AllocationStatus.HUMAN_ESCALATION
    assert decision.escalations[0].source == "knowledge_agent"


def test_no_available_technician() -> None:
    """14. Visit with no eligible technician escalates with clear reason."""
    c1 = _customer("CUST-1", "Aarav", 12.9784, 77.6408)
    t1 = _tech("TECH-1", "Rajesh", [ApplianceType.AIR_CONDITIONER], [])
    v1 = _visit("VIS-1", "CUST-1", ApplianceType.AIR_CONDITIONER, TimeSlot.MORNING_LATE)

    decision = DecisionAgent().generate_schedule([c1], [v1], [t1], [])

    assert decision.unassigned_visits[0].allocation_status == AllocationStatus.HUMAN_ESCALATION
    assert decision.escalations[0].source == "no_eligible_technician"


def test_location_based_ranking_among_eligible_technicians() -> None:
    """15. Nearest eligible technician is selected based on Haversine distance."""
    c1 = _customer("CUST-1", "Aarav", 12.9784, 77.6408)  # Indiranagar
    t_far = _tech(
        "TECH-FAR",
        "Far Tech",
        [ApplianceType.AIR_CONDITIONER],
        [TimeSlot.MORNING_LATE],
        lat=12.8452,
        lon=77.6602,  # Electronic City
    )
    t_near = _tech(
        "TECH-NEAR",
        "Near Tech",
        [ApplianceType.AIR_CONDITIONER],
        [TimeSlot.MORNING_LATE],
        lat=12.9716,
        lon=77.6412,  # Indiranagar
    )
    v1 = _visit("VIS-1", "CUST-1", ApplianceType.AIR_CONDITIONER, TimeSlot.MORNING_LATE)

    decision = DecisionAgent().generate_schedule([c1], [v1], [t_far, t_near], [])

    assert len(decision.technician_schedules["TECH-NEAR"].assignments) == 1
    assert decision.technician_schedules["TECH-FAR"].assignments == []


def test_multiple_appointments_for_one_technician() -> None:
    """16. One technician receives multiple non-overlapping slots with travel buffer."""
    c1 = _customer("CUST-1", "Aarav", 12.9784, 77.6408)
    c2 = _customer("CUST-2", "Priya", 12.9698, 77.7500)
    t1 = _tech(
        "TECH-1",
        "Rajesh",
        [ApplianceType.AIR_CONDITIONER, ApplianceType.REFRIGERATOR],
        [TimeSlot.MORNING_EARLY, TimeSlot.AFTERNOON],
    )
    v1 = _visit("VIS-1", "CUST-1", ApplianceType.AIR_CONDITIONER, TimeSlot.MORNING_EARLY)
    v2 = _visit("VIS-2", "CUST-2", ApplianceType.REFRIGERATOR, TimeSlot.AFTERNOON)

    decision = DecisionAgent().generate_schedule([c1, c2], [v1, v2], [t1], [])

    assert decision.validation_passed is True
    assignments = decision.technician_schedules["TECH-1"].assignments
    assert [a.visit_id for a in assignments] == ["VIS-1", "VIS-2"]


def test_invalid_scheduling_data_raises_error() -> None:
    """17. Unknown customer reference or duplicate visit ID raises ValueError."""
    c1 = _customer("CUST-1", "Aarav", 12.9784, 77.6408)
    t1 = _tech("TECH-1", "Rajesh", [ApplianceType.AIR_CONDITIONER], [TimeSlot.MORNING_EARLY])
    bad_visit = _visit("VIS-1", "CUST-MISSING", ApplianceType.AIR_CONDITIONER, TimeSlot.MORNING_EARLY)

    with pytest.raises(ValueError, match="unknown customer"):
        DecisionAgent().generate_schedule([c1], [bad_visit], [t1], [])


def test_appointment_date_filtering_and_empty_visits() -> None:
    """Only visits matching requested appointment_date are scheduled; others untouched."""
    c1 = _customer("CUST-1", "Aarav", 12.9784, 77.6408)
    c2 = _customer("CUST-2", "Priya", 12.9352, 77.6245)
    t1 = _tech(
        "TECH-1",
        "Rajesh",
        [ApplianceType.AIR_CONDITIONER],
        [TimeSlot.MORNING_EARLY, TimeSlot.MORNING_LATE],
    )
    other_date = TARGET_DATE + timedelta(days=1)
    v_target = _visit("VIS-1", "CUST-1", ApplianceType.AIR_CONDITIONER, TimeSlot.MORNING_EARLY)
    v_other = Visit(
        visit_id="VIS-2",
        customer_id="CUST-2",
        appointment_date=other_date,
        preferred_slot=TimeSlot.MORNING_LATE,
        technician_id=None,
        appliance_type=ApplianceType.AIR_CONDITIONER,
        booking_status=BookingStatus.CONFIRMED,
        confirmation_status=ConfirmationStatus.CONFIRMED,
    )

    decision = DecisionAgent().generate_schedule(
        [c1, c2], [v_target, v_other], [t1], [], appointment_date=TARGET_DATE
    )

    assert decision.appointment_date == TARGET_DATE
    assignments = decision.technician_schedules["TECH-1"].assignments
    assert [a.visit_id for a in assignments] == ["VIS-1"]
    assert v_other.appointment_date == other_date

    empty_decision = DecisionAgent().generate_schedule(
        [c1], [], [t1], [], appointment_date=TARGET_DATE
    )
    assert empty_decision.validation_passed is True
    assert empty_decision.technician_schedules["TECH-1"].assignments == []


def test_cancellation_edge_cases() -> None:
    """Cover cancellation with None tech, unknown tech, and already-available slot."""
    c1 = _customer("CUST-1", "Aarav", 12.9784, 77.6408)
    c2 = _customer("CUST-2", "Priya", 12.9352, 77.6245)
    c3 = _customer("CUST-3", "Rohan", 12.9698, 77.7500)
    t1 = _tech("TECH-1", "Rajesh", [ApplianceType.REFRIGERATOR], [TimeSlot.MORNING_EARLY])

    v_no_tech = _visit(
        "VIS-1",
        "CUST-1",
        ApplianceType.REFRIGERATOR,
        TimeSlot.MORNING_LATE,
        booking=BookingStatus.CANCELLED,
        confirmation=ConfirmationStatus.DECLINED,
        tech_id=None,
    )
    v_unknown_tech = _visit(
        "VIS-2",
        "CUST-2",
        ApplianceType.REFRIGERATOR,
        TimeSlot.AFTERNOON,
        booking=BookingStatus.CANCELLED,
        confirmation=ConfirmationStatus.DECLINED,
        tech_id="TECH-UNKNOWN",
    )
    v_already_avail = _visit(
        "VIS-3",
        "CUST-3",
        ApplianceType.REFRIGERATOR,
        TimeSlot.MORNING_EARLY,
        booking=BookingStatus.CANCELLED,
        confirmation=ConfirmationStatus.DECLINED,
        tech_id="TECH-1",
    )

    decision = DecisionAgent().generate_schedule(
        [c1, c2, c3], [v_no_tech, v_unknown_tech, v_already_avail], [t1], []
    )

    assert decision.technician_schedules["TECH-1"].remaining_available_slots == [
        TimeSlot.MORNING_EARLY
    ]
    reasons = {u.visit_id: u.reason for u in decision.unassigned_visits}
    assert "no technician was previously assigned" in reasons["VIS-1"]
    assert "does not exist" in reasons["VIS-2"]
    assert "already available" in reasons["VIS-3"]


def test_reschedule_without_specified_slot_or_unavailable_slot() -> None:
    """Reschedule without slot goes to PENDING_DETAILS; unavailable slot escalates."""
    c1 = _customer("CUST-1", "Aarav", 12.9784, 77.6408)
    c2 = _customer("CUST-2", "Priya", 12.9352, 77.6245)
    t1 = _tech("TECH-1", "Rajesh", [ApplianceType.MICROWAVE], [TimeSlot.EVENING_EARLY])

    v_no_slot = _visit(
        "VIS-1",
        "CUST-1",
        ApplianceType.MICROWAVE,
        TimeSlot.MORNING_EARLY,
        booking=BookingStatus.RESCHEDULED,
        confirmation=ConfirmationStatus.RESCHEDULE_REQUESTED,
    )
    v_unavail_slot = _visit(
        "VIS-2",
        "CUST-2",
        ApplianceType.MICROWAVE,
        TimeSlot.MORNING_LATE,
        booking=BookingStatus.RESCHEDULED,
        confirmation=ConfirmationStatus.RESCHEDULE_REQUESTED,
    )
    interactions = {
        "VIS-2": CustomerInteractionInput(
            customer_id="CUST-2",
            visit_id="VIS-2",
            requested_slot=TimeSlot.AFTERNOON,  # TECH-1 only has EVENING_EARLY
        )
    }

    decision = DecisionAgent().generate_schedule(
        [c1, c2], [v_no_slot, v_unavail_slot], [t1], [], interactions
    )

    assert decision.technician_schedules["TECH-1"].assignments == []
    status_by_visit = {u.visit_id: u.allocation_status for u in decision.unassigned_visits}
    assert status_by_visit["VIS-1"] == AllocationStatus.PENDING_DETAILS
    assert status_by_visit["VIS-2"] == AllocationStatus.HUMAN_ESCALATION


def test_preceding_location_and_travel_buffer_rules() -> None:
    """Verify preceding-appointment origin, pre-existing later slot, and buffer checks."""
    # T1 starts in Indiranagar; T2 starts in Electronic City
    t1 = _tech(
        "TECH-1",
        "Indiranagar Tech",
        [ApplianceType.AIR_CONDITIONER],
        [TimeSlot.MORNING_EARLY, TimeSlot.AFTERNOON],
        lat=12.9716,
        lon=77.6412,
    )
    t2 = _tech(
        "TECH-2",
        "ECity Tech",
        [ApplianceType.AIR_CONDITIONER],
        [TimeSlot.AFTERNOON],
        lat=12.8452,
        lon=77.6602,
    )
    # VIS-1 puts TECH-1 in Electronic City at 09:00-11:00; VIS-2 is also in Electronic City at 14:00-16:00.
    # Because TECH-1's preceding appointment is in Electronic City (0 km), TECH-1 beats TECH-2 or ties closely.
    c_ecity_1 = _customer("CUST-1", "ECity1", 12.8452, 77.6602)
    c_ecity_2 = _customer("CUST-2", "ECity2", 12.8455, 77.6605)
    v1 = _visit("VIS-1", "CUST-1", ApplianceType.AIR_CONDITIONER, TimeSlot.MORNING_EARLY)
    v2 = _visit("VIS-2", "CUST-2", ApplianceType.AIR_CONDITIONER, TimeSlot.AFTERNOON)

    # Force VIS-1 onto TECH-1 (only TECH-1 has MORNING_EARLY)
    decision = DecisionAgent(travel_buffer_minutes=30).generate_schedule(
        [c_ecity_1, c_ecity_2], [v1, v2], [t1, t2], []
    )
    assert decision.validation_passed is True
    # Sufficient buffer (11:00 -> 14:00 = 180 min >= 30 min): TECH-1 gets both
    assert len(decision.technician_schedules["TECH-1"].assignments) == 2

    # Test appointment BEFORE an existing later assignment uses base_location
    agent = DecisionAgent(travel_buffer_minutes=30)
    later_assignment = ScheduledAssignment(
        visit_id="VIS-LATER",
        customer_id="CUST-1",
        technician_id="TECH-1",
        appointment_date=TARGET_DATE,
        time_slot=TimeSlot.AFTERNOON,
        appliance_type=ApplianceType.AIR_CONDITIONER,
        allocation_status=AllocationStatus.SCHEDULED,
        decision_reason="Later slot",
    )
    origin_before = agent._origin_for_slot(
        t1, TimeSlot.MORNING_EARLY, [later_assignment], {"CUST-1": c_ecity_1}
    )
    assert origin_before == t1.base_location

    origin_after = agent._origin_for_slot(
        t1, TimeSlot.EVENING_EARLY, [later_assignment], {"CUST-1": c_ecity_1}
    )
    assert origin_after == c_ecity_1.location


def test_validate_schedule_catches_all_invalid_conditions() -> None:
    """Deliberately invalid ScheduleDecision triggers all validate_schedule rules."""
    t1 = _tech(
        "TECH-1",
        "Rajesh",
        [ApplianceType.AIR_CONDITIONER],
        [TimeSlot.MORNING_EARLY, TimeSlot.MORNING_LATE, TimeSlot.MIDDAY],
        end="18:00",
    )
    other_date = TARGET_DATE + timedelta(days=1)

    bad_decision = ScheduleDecision(
        appointment_date=TARGET_DATE,
        technician_schedules={
            "TECH-1": TechnicianSchedule(
                technician_id="TECH-1",
                technician_name="Rajesh",
                assignments=[
                    ScheduledAssignment(
                        visit_id="VIS-1",
                        customer_id="CUST-1",
                        technician_id="TECH-OTHER",  # mismatch with key
                        appointment_date=other_date,  # mismatch with decision date
                        time_slot=TimeSlot.EVENING_LATE,  # not in available_slots & outside hours
                        appliance_type=ApplianceType.DISHWASHER,  # skill mismatch
                        allocation_status=AllocationStatus.SCHEDULED,
                        decision_reason="Bad 1",
                    ),
                    ScheduledAssignment(
                        visit_id="VIS-1",  # duplicate visit_id
                        customer_id="CUST-1",  # duplicate customer_id
                        technician_id="TECH-1",
                        appointment_date=TARGET_DATE,
                        time_slot=TimeSlot.MORNING_LATE,
                        appliance_type=ApplianceType.AIR_CONDITIONER,
                        allocation_status=AllocationStatus.SCHEDULED,
                        decision_reason="Bad 2",
                    ),
                    ScheduledAssignment(
                        visit_id="VIS-3",
                        customer_id="CUST-3",
                        technician_id="TECH-1",
                        appointment_date=TARGET_DATE,
                        time_slot=TimeSlot.MIDDAY,  # 13:00-15:00 violates 30m buffer after 11:00-13:00
                        appliance_type=ApplianceType.AIR_CONDITIONER,
                        allocation_status=AllocationStatus.SCHEDULED,
                        decision_reason="Bad 3",
                    ),
                ],
            )
        },
    )

    errors = validate_schedule(bad_decision, [t1], travel_buffer_minutes=30)
    combined = "\n".join(errors)
    assert "does not match schedule key" in combined
    assert "does not match schedule date" in combined
    assert "not in technician 'TECH-1' declared or freed availability" in combined
    assert "Duplicate visit_id" in combined
    assert "multiple assignments" in combined
    assert "lacks skill" in combined
    assert "outside working hours" in combined
    assert "conflicting/overlapping slots" in combined


def test_additional_input_validations() -> None:
    """Reject invalid config, duplicate tech/waiting IDs, bad hours, unknown tech."""
    with pytest.raises(ValueError, match="positive"):
        DecisionAgent(appointment_duration_minutes=0)
    with pytest.raises(ValueError, match="non-negative"):
        DecisionAgent(travel_buffer_minutes=-5)

    t1 = _tech("TECH-1", "Rajesh", [ApplianceType.AIR_CONDITIONER], [TimeSlot.MORNING_EARLY])
    with pytest.raises(ValueError, match="Duplicate technician_id"):
        DecisionAgent().generate_schedule([], [], [t1, t1], [])

    bad_hours_tech = _tech(
        "TECH-BAD",
        "Bad Hours",
        [ApplianceType.AIR_CONDITIONER],
        [TimeSlot.MORNING_EARLY],
        start="18:00",
        end="09:00",
    )
    with pytest.raises(ValueError, match="invalid working hours"):
        DecisionAgent().generate_schedule([], [], [bad_hours_tech], [])

    w1 = _waiting("CUST-101", pos=1)
    w2 = _waiting("CUST-101", pos=2)
    with pytest.raises(ValueError, match="Duplicate waiting-list customer_id"):
        DecisionAgent().generate_schedule([], [], [t1], [w1, w2])

    w3 = _waiting("CUST-102", pos=1)
    with pytest.raises(ValueError, match="Duplicate waiting-list queue_position"):
        DecisionAgent().generate_schedule([], [], [t1], [w1, w3])

    c1 = _customer("CUST-1", "Aarav", 12.9784, 77.6408)
    v_unknown_tech = _visit(
        "VIS-1",
        "CUST-1",
        ApplianceType.AIR_CONDITIONER,
        TimeSlot.MORNING_EARLY,
        tech_id="TECH-NOPE",
    )
    with pytest.raises(ValueError, match="unknown technician"):
        DecisionAgent().generate_schedule([c1], [v_unknown_tech], [t1], [])
