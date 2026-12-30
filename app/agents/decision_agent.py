"""Level 5 Decision Agent: deterministic scheduling, waiting-list & escalation."""

from __future__ import annotations

from datetime import date
from typing import Optional

from app.config import settings
from app.schemas.customer import Customer, Location, WaitingListEntry, WaitingListStatus
from app.schemas.decision import (
    AllocationStatus,
    CustomerInteractionInput,
    EscalationCase,
    ScheduleDecision,
    ScheduledAssignment,
    TechnicianSchedule,
    UnassignedVisit,
    WaitingListOutcome,
)
from app.schemas.details import RepairDetails
from app.schemas.state import CallStatus, CustomerChoice
from app.schemas.technician import Technician, Weekday
from app.schemas.visit import ApplianceType, BookingStatus, ConfirmationStatus, TimeSlot, Visit
from app.services.distance import calculate_distance
from app.services.persistence_service import PersistenceOutcome, PersistenceService

SAFETY_KEYWORDS: tuple[str, ...] = (
    "burning smell",
    "smoke",
    "spark",
    "sparks",
    "short circuit",
    "fire",
    "electric shock",
    "gas leak",
    "melting wire",
    "jalne ki badboo",
    "dhua",
    "chingari",
)

WEEKDAY_BY_INDEX: tuple[Weekday, ...] = (
    Weekday.MON,
    Weekday.TUE,
    Weekday.WED,
    Weekday.THU,
    Weekday.FRI,
    Weekday.SAT,
    Weekday.SUN,
)


def _hhmm_to_minutes(hhmm: str) -> int:
    """Convert 'HH:MM' to minutes since midnight, validating 24h bounds."""
    parts = hhmm.strip().split(":", maxsplit=1)
    if len(parts) != 2:
        raise ValueError(f"Invalid time format '{hhmm}'. Expected HH:MM.")
    hour, minute = int(parts[0]), int(parts[1])
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        raise ValueError(f"Invalid time value '{hhmm}'. Expected 00:00-23:59.")
    return hour * 60 + minute


def _slot_bounds(slot: TimeSlot) -> tuple[int, int]:
    """Return (start_minutes, end_minutes) for a TimeSlot."""
    start_str, end_str = slot.value.split("-", maxsplit=1)
    return _hhmm_to_minutes(start_str), _hhmm_to_minutes(end_str)


def _slots_conflict(
    slot_a: TimeSlot, slot_b: TimeSlot, travel_buffer_minutes: int
) -> bool:
    """Return True if two slots overlap or violate the required travel buffer."""
    a_start, a_end = _slot_bounds(slot_a)
    b_start, b_end = _slot_bounds(slot_b)

    if a_start < b_end and b_start < a_end:
        return True
    if a_end <= b_start and (b_start - a_end) < travel_buffer_minutes:
        return True
    if b_end <= a_start and (a_start - b_end) < travel_buffer_minutes:
        return True
    return False


def _fits_working_hours(
    technician: Technician,
    slot: TimeSlot,
    appointment_date: date,
    appointment_duration_minutes: int,
) -> bool:
    """Check weekday, shift bounds, and minimum appointment duration."""
    weekday = WEEKDAY_BY_INDEX[appointment_date.weekday()]
    if weekday not in technician.working_hours.working_days:
        return False

    shift_start = _hhmm_to_minutes(technician.working_hours.start_time)
    shift_end = _hhmm_to_minutes(technician.working_hours.end_time)
    slot_start, slot_end = _slot_bounds(slot)

    if slot_start < shift_start or slot_end > shift_end:
        return False
    if (slot_end - slot_start) < appointment_duration_minutes:
        return False
    return True


def _extract_repair_details(
    interaction: Optional[CustomerInteractionInput],
) -> Optional[RepairDetails]:
    """Return RepairDetails from interaction input if available."""
    if interaction is None:
        return None
    if interaction.repair_details is not None:
        return interaction.repair_details
    if interaction.detail_result is not None:
        return interaction.detail_result.repair_details
    return None


def _detect_safety_issue(
    interaction: Optional[CustomerInteractionInput],
) -> Optional[str]:
    """Detect safety-critical keywords from extracted details or conversation."""
    if interaction is None:
        return None

    texts: list[str] = []
    details = _extract_repair_details(interaction)
    if details and details.appliance_problem:
        texts.append(details.appliance_problem)
    if interaction.detail_result is not None:
        state = interaction.detail_result.state
        if state.extracted_appliance_problem:
            texts.append(state.extracted_appliance_problem)
        for turn in state.conversation_history:
            if turn.role == "customer":
                texts.append(turn.content)

    combined = " ".join(texts).lower()
    for keyword in SAFETY_KEYWORDS:
        if keyword in combined:
            return f"Safety-critical issue reported ('{keyword}'); requires immediate human review."
    return None


def _parse_slot_from_text(slot_text: Optional[str]) -> Optional[TimeSlot]:
    """Map an exact TimeSlot string (e.g. '14:00-16:00') to TimeSlot if valid."""
    if not slot_text:
        return None
    cleaned = slot_text.strip()
    for slot in TimeSlot:
        if slot.value == cleaned:
            return slot
    return None


def validate_schedule(
    decision: ScheduleDecision,
    technicians: list[Technician],
    appointment_duration_minutes: int = 90,
    travel_buffer_minutes: int = 30,
    freed_slots_by_tech: Optional[dict[str, set[TimeSlot]]] = None,
) -> list[str]:
    """Validate a complete ScheduleDecision against double-booking and eligibility rules."""
    errors: list[str] = []
    tech_map = {t.technician_id: t for t in technicians}
    freed_map = freed_slots_by_tech or {}
    seen_visits: set[str] = set()
    seen_customers: set[str] = set()

    for tech_id, schedule in decision.technician_schedules.items():
        if tech_id not in tech_map:
            errors.append(f"Unknown technician_id '{tech_id}' in schedule.")
            continue
        tech = tech_map[tech_id]
        declared_slots = set(tech.available_slots) | freed_map.get(tech_id, set())

        for idx, assignment in enumerate(schedule.assignments):
            if assignment.technician_id != tech_id:
                errors.append(
                    f"Assignment '{assignment.visit_id}' technician_id "
                    f"'{assignment.technician_id}' does not match schedule key '{tech_id}'."
                )

            if assignment.appointment_date != decision.appointment_date:
                errors.append(
                    f"Assignment '{assignment.visit_id}' date '{assignment.appointment_date}' "
                    f"does not match schedule date '{decision.appointment_date}'."
                )

            if assignment.time_slot not in declared_slots:
                errors.append(
                    f"Assignment '{assignment.visit_id}' slot '{assignment.time_slot.value}' "
                    f"is not in technician '{tech_id}' declared or freed availability."
                )

            if assignment.visit_id in seen_visits:
                errors.append(f"Duplicate visit_id '{assignment.visit_id}' in schedule.")
            seen_visits.add(assignment.visit_id)

            if assignment.customer_id in seen_customers:
                errors.append(
                    f"Customer '{assignment.customer_id}' has multiple assignments."
                )
            seen_customers.add(assignment.customer_id)

            if assignment.appliance_type not in tech.skills:
                errors.append(
                    f"Technician '{tech_id}' lacks skill '{assignment.appliance_type.value}' "
                    f"for visit '{assignment.visit_id}'."
                )

            if not _fits_working_hours(
                tech,
                assignment.time_slot,
                assignment.appointment_date,
                appointment_duration_minutes,
            ):
                errors.append(
                    f"Assignment '{assignment.visit_id}' slot '{assignment.time_slot.value}' "
                    f"is outside working hours for technician '{tech_id}'."
                )

            for other in schedule.assignments[idx + 1 :]:
                if _slots_conflict(
                    assignment.time_slot, other.time_slot, travel_buffer_minutes
                ):
                    errors.append(
                        f"Technician '{tech_id}' has conflicting/overlapping slots "
                        f"'{assignment.time_slot.value}' and '{other.time_slot.value}'."
                    )

    return errors


class DecisionAgent:
    """Deterministic scheduler combining Level 1-4 outputs into a validated schedule.

    Note: Uses a simplified fixed ``travel_buffer_minutes`` between consecutive
    appointments rather than guaranteed real-world road travel feasibility.
    """

    def __init__(
        self,
        appointment_duration_minutes: Optional[int] = None,
        travel_buffer_minutes: Optional[int] = None,
        persistence_service: Optional[PersistenceService] = None,
    ) -> None:
        duration = (
            appointment_duration_minutes
            if appointment_duration_minutes is not None
            else settings.default_appointment_duration_minutes
        )
        buffer = (
            travel_buffer_minutes
            if travel_buffer_minutes is not None
            else settings.travel_buffer_minutes
        )
        if duration <= 0:
            raise ValueError(
                f"appointment_duration_minutes must be positive, got {duration}."
            )
        if buffer < 0:
            raise ValueError(
                f"travel_buffer_minutes must be non-negative, got {buffer}."
            )
        self.appointment_duration_minutes = duration
        self.travel_buffer_minutes = buffer
        self.persistence_service = persistence_service
        self.last_persistence_outcome: Optional[PersistenceOutcome] = None

    def _origin_for_slot(
        self,
        technician: Technician,
        target_slot: TimeSlot,
        existing_assignments: list[ScheduledAssignment],
        customer_map: dict[str, Customer],
    ) -> Location:
        """Return preceding appointment's location if one exists, else technician base."""
        target_start, _ = _slot_bounds(target_slot)
        preceding: list[tuple[int, ScheduledAssignment]] = []
        for assignment in existing_assignments:
            _, end_min = _slot_bounds(assignment.time_slot)
            if end_min <= target_start:
                preceding.append((end_min, assignment))

        if not preceding:
            return technician.base_location

        preceding.sort(key=lambda item: item[0], reverse=True)
        last_assignment = preceding[0][1]
        prev_customer = customer_map.get(last_assignment.customer_id)
        return prev_customer.location if prev_customer else technician.base_location

    def _is_technician_eligible(
        self,
        technician: Technician,
        appliance_type: ApplianceType,
        slot: TimeSlot,
        appointment_date: date,
        current_assignments: list[ScheduledAssignment],
        remaining_slots: list[TimeSlot],
    ) -> bool:
        """Check skill, slot availability, working hours, and overlap/travel buffer."""
        if appliance_type not in technician.skills:
            return False
        if slot not in remaining_slots:
            return False
        if not _fits_working_hours(
            technician, slot, appointment_date, self.appointment_duration_minutes
        ):
            return False
        for existing in current_assignments:
            if _slots_conflict(existing.time_slot, slot, self.travel_buffer_minutes):
                return False
        return True

    def _select_best_technician(
        self,
        technicians: list[Technician],
        appliance_type: ApplianceType,
        slot: TimeSlot,
        appointment_date: date,
        target_location: Location,
        schedules: dict[str, TechnicianSchedule],
        customer_map: dict[str, Customer],
    ) -> Optional[tuple[Technician, float]]:
        """Rank eligible technicians by Haversine distance from their origin location."""
        candidates: list[tuple[float, Technician]] = []

        for tech in technicians:
            tech_schedule = schedules[tech.technician_id]
            if not self._is_technician_eligible(
                technician=tech,
                appliance_type=appliance_type,
                slot=slot,
                appointment_date=appointment_date,
                current_assignments=tech_schedule.assignments,
                remaining_slots=tech_schedule.remaining_available_slots,
            ):
                continue

            origin = self._origin_for_slot(
                tech, slot, tech_schedule.assignments, customer_map
            )
            dist_km = round(
                calculate_distance(
                    origin.latitude,
                    origin.longitude,
                    target_location.latitude,
                    target_location.longitude,
                ),
                3,
            )
            candidates.append((dist_km, tech))

        if not candidates:
            return None

        candidates.sort(key=lambda item: (item[0], item[1].technician_id))
        best_dist, best_tech = candidates[0]
        return best_tech, best_dist

    def _assign_to_schedule(
        self,
        schedules: dict[str, TechnicianSchedule],
        technician: Technician,
        assignment: ScheduledAssignment,
    ) -> None:
        """Record an assignment and remove conflicting/used slots from remaining_slots."""
        tech_schedule = schedules[technician.technician_id]
        tech_schedule.assignments.append(assignment)
        tech_schedule.assignments.sort(key=lambda a: _slot_bounds(a.time_slot)[0])
        tech_schedule.remaining_available_slots = [
            s
            for s in tech_schedule.remaining_available_slots
            if not _slots_conflict(s, assignment.time_slot, self.travel_buffer_minutes)
        ]

    def generate_schedule(
        self,
        customers: list[Customer],
        visits: list[Visit],
        technicians: list[Technician],
        waiting_list: list[WaitingListEntry],
        interactions: Optional[dict[str, CustomerInteractionInput]] = None,
        appointment_date: Optional[date] = None,
    ) -> ScheduleDecision:
        """Generate a validated technician schedule, waiting-list plan, and escalations."""
        customer_map: dict[str, Customer] = {}
        for c in customers:
            if c.customer_id in customer_map:
                raise ValueError(f"Duplicate customer_id '{c.customer_id}' in customers.")
            customer_map[c.customer_id] = c

        tech_map: dict[str, Technician] = {}
        for t in technicians:
            if t.technician_id in tech_map:
                raise ValueError(
                    f"Duplicate technician_id '{t.technician_id}' in technicians."
                )
            shift_start = _hhmm_to_minutes(t.working_hours.start_time)
            shift_end = _hhmm_to_minutes(t.working_hours.end_time)
            if shift_start >= shift_end:
                raise ValueError(
                    f"Technician '{t.technician_id}' has invalid working hours "
                    f"{t.working_hours.start_time}-{t.working_hours.end_time}: "
                    "start_time must be earlier than end_time."
                )
            tech_map[t.technician_id] = t

        seen_waiting_customers: set[str] = set()
        seen_queue_positions: set[int] = set()
        for entry in waiting_list:
            if entry.customer_id in seen_waiting_customers:
                raise ValueError(
                    f"Duplicate waiting-list customer_id '{entry.customer_id}'."
                )
            seen_waiting_customers.add(entry.customer_id)
            if entry.queue_position in seen_queue_positions:
                raise ValueError(
                    f"Duplicate waiting-list queue_position {entry.queue_position}."
                )
            seen_queue_positions.add(entry.queue_position)

        interaction_map = interactions or {}

        # Validate input visit integrity before scheduling
        seen_visit_ids: set[str] = set()
        for visit in visits:
            if visit.visit_id in seen_visit_ids:
                raise ValueError(f"Duplicate visit_id '{visit.visit_id}' in input visits.")
            seen_visit_ids.add(visit.visit_id)
            if visit.customer_id not in customer_map:
                raise ValueError(
                    f"Visit '{visit.visit_id}' references unknown customer '{visit.customer_id}'."
                )
            is_cancelled_visit = (
                visit.booking_status == BookingStatus.CANCELLED
                or visit.confirmation_status == ConfirmationStatus.DECLINED
            )
            if (
                visit.technician_id is not None
                and visit.technician_id not in tech_map
                and not is_cancelled_visit
            ):
                raise ValueError(
                    f"Visit '{visit.visit_id}' references unknown technician '{visit.technician_id}'."
                )

        target_date = appointment_date or (
            visits[0].appointment_date if visits else settings.tomorrow_date
        )
        # Filter strictly to visits matching target_date without mutating visit records
        date_visits = [v for v in visits if v.appointment_date == target_date]

        schedules: dict[str, TechnicianSchedule] = {
            t.technician_id: TechnicianSchedule(
                technician_id=t.technician_id,
                technician_name=t.name,
                assignments=[],
                remaining_available_slots=list(t.available_slots),
            )
            for t in technicians
        }
        freed_slots_by_tech: dict[str, set[TimeSlot]] = {
            t.technician_id: set() for t in technicians
        }

        unassigned_visits: list[UnassignedVisit] = []
        escalations: list[EscalationCase] = []
        confirmed_queue: list[tuple[Visit, Customer, Optional[CustomerInteractionInput]]] = []
        reschedule_queue: list[tuple[Visit, Customer, Optional[CustomerInteractionInput]]] = []

        # Phase 1: Classify visits for target_date
        for visit in sorted(date_visits, key=lambda v: v.visit_id):
            customer = customer_map[visit.customer_id]
            interaction = interaction_map.get(visit.visit_id) or interaction_map.get(
                visit.customer_id
            )

            # 1a. Knowledge Agent escalation
            if (
                interaction is not None
                and interaction.knowledge_result is not None
                and interaction.knowledge_result.requires_human
            ):
                reason = (
                    interaction.knowledge_result.escalation_reason
                    or "Unsupported customer question escalated by Knowledge Agent."
                )
                unassigned_visits.append(
                    UnassignedVisit(
                        visit_id=visit.visit_id,
                        customer_id=customer.customer_id,
                        allocation_status=AllocationStatus.HUMAN_ESCALATION,
                        reason=reason,
                    )
                )
                escalations.append(
                    EscalationCase(
                        customer_id=customer.customer_id,
                        visit_id=visit.visit_id,
                        reason=reason,
                        source="knowledge_agent",
                    )
                )
                continue

            # 1b. Safety escalation
            safety_reason = _detect_safety_issue(interaction)
            if safety_reason is not None:
                unassigned_visits.append(
                    UnassignedVisit(
                        visit_id=visit.visit_id,
                        customer_id=customer.customer_id,
                        allocation_status=AllocationStatus.HUMAN_ESCALATION,
                        reason=safety_reason,
                    )
                )
                escalations.append(
                    EscalationCase(
                        customer_id=customer.customer_id,
                        visit_id=visit.visit_id,
                        reason=safety_reason,
                        source="safety",
                    )
                )
                continue

            # 1c. Explicit upstream escalation flag
            if interaction is not None and interaction.human_escalation_required:
                reason = (
                    interaction.escalation_reason
                    or "Human review requested by upstream agent."
                )
                unassigned_visits.append(
                    UnassignedVisit(
                        visit_id=visit.visit_id,
                        customer_id=customer.customer_id,
                        allocation_status=AllocationStatus.HUMAN_ESCALATION,
                        reason=reason,
                    )
                )
                escalations.append(
                    EscalationCase(
                        customer_id=customer.customer_id,
                        visit_id=visit.visit_id,
                        reason=reason,
                        source="upstream_agent",
                    )
                )
                continue

            # Determine latest choice/status (DetailAgent revision overrides CallSession)
            latest_choice: Optional[CustomerChoice] = None
            call_status: Optional[CallStatus] = None
            if interaction is not None and interaction.call_session is not None:
                latest_choice = interaction.call_session.customer_choice
                call_status = interaction.call_session.call_status
            if interaction is not None and interaction.detail_result is not None:
                if interaction.detail_result.state.customer_choice is not None:
                    latest_choice = interaction.detail_result.state.customer_choice

            # 1d. Opt-out
            if (
                latest_choice == CustomerChoice.OPT_OUT
                or call_status in (CallStatus.OPTED_OUT, CallStatus.SKIPPED_OPT_OUT)
                or customer.contact_preferences.voice_call_opt_out
            ):
                unassigned_visits.append(
                    UnassignedVisit(
                        visit_id=visit.visit_id,
                        customer_id=customer.customer_id,
                        allocation_status=AllocationStatus.OPTED_OUT,
                        reason="Customer opted out of voice calls; excluded from outreach.",
                    )
                )
                continue

            # 1e. Cancellation (frees capacity only when previous technician is known)
            if (
                latest_choice == CustomerChoice.CANCEL
                or visit.booking_status == BookingStatus.CANCELLED
                or visit.confirmation_status == ConfirmationStatus.DECLINED
            ):
                if visit.technician_id is None:
                    cancel_reason = (
                        "Appointment cancelled; no technician was previously assigned "
                        "so capacity could not be reliably released."
                    )
                elif visit.technician_id not in schedules:
                    cancel_reason = (
                        f"Appointment cancelled; previous technician '{visit.technician_id}' "
                        "does not exist so capacity could not be reliably released."
                    )
                elif (
                    visit.preferred_slot
                    in schedules[visit.technician_id].remaining_available_slots
                ):
                    cancel_reason = (
                        f"Appointment cancelled; slot {visit.preferred_slot.value} for "
                        f"technician {visit.technician_id} was already available."
                    )
                else:
                    schedules[visit.technician_id].remaining_available_slots.append(
                        visit.preferred_slot
                    )
                    freed_slots_by_tech[visit.technician_id].add(visit.preferred_slot)
                    cancel_reason = (
                        f"Appointment cancelled; freed slot {visit.preferred_slot.value} "
                        f"for technician {visit.technician_id}."
                    )

                unassigned_visits.append(
                    UnassignedVisit(
                        visit_id=visit.visit_id,
                        customer_id=customer.customer_id,
                        allocation_status=AllocationStatus.CANCELLED,
                        reason=cancel_reason,
                    )
                )
                continue

            # 1f. No-answer / unreachable
            if (
                call_status == CallStatus.NO_ANSWER
                or visit.confirmation_status == ConfirmationStatus.UNREACHABLE
            ):
                unassigned_visits.append(
                    UnassignedVisit(
                        visit_id=visit.visit_id,
                        customer_id=customer.customer_id,
                        allocation_status=AllocationStatus.NO_ANSWER,
                        reason="Customer did not answer outreach call; not treated as confirmed.",
                    )
                )
                continue

            # 1g. Missing / unclear repair details
            if interaction is not None and interaction.detail_result is not None:
                if (
                    not interaction.detail_result.is_complete
                    and latest_choice != CustomerChoice.RESCHEDULE
                ) or (
                    interaction.detail_result.repair_details.needs_clarification
                    and latest_choice != CustomerChoice.RESCHEDULE
                ):
                    reason = (
                        interaction.detail_result.repair_details.clarification_reason
                        or "Required repair details are missing or ambiguous."
                    )
                    unassigned_visits.append(
                        UnassignedVisit(
                            visit_id=visit.visit_id,
                            customer_id=customer.customer_id,
                            allocation_status=AllocationStatus.PENDING_DETAILS,
                            reason=reason,
                        )
                    )
                    escalations.append(
                        EscalationCase(
                            customer_id=customer.customer_id,
                            visit_id=visit.visit_id,
                            reason=reason,
                            source="missing_details",
                        )
                    )
                    continue

            # 1h. Reschedule requested
            if (
                latest_choice == CustomerChoice.RESCHEDULE
                or visit.booking_status == BookingStatus.RESCHEDULED
                or visit.confirmation_status == ConfirmationStatus.RESCHEDULE_REQUESTED
            ):
                reschedule_queue.append((visit, customer, interaction))
                continue

            # 1i. Confirmed
            if (
                latest_choice == CustomerChoice.CONFIRM
                or visit.booking_status == BookingStatus.CONFIRMED
                or visit.confirmation_status == ConfirmationStatus.CONFIRMED
            ):
                confirmed_queue.append((visit, customer, interaction))
                continue

            # 1j. Unresolved / pending without confirmation -> human review
            reason = "Visit remains unconfirmed or unresolved; routed for human review."
            unassigned_visits.append(
                UnassignedVisit(
                    visit_id=visit.visit_id,
                    customer_id=customer.customer_id,
                    allocation_status=AllocationStatus.HUMAN_ESCALATION,
                    reason=reason,
                )
            )
            escalations.append(
                EscalationCase(
                    customer_id=customer.customer_id,
                    visit_id=visit.visit_id,
                    reason=reason,
                    source="unresolved_status",
                )
            )

        # Phase 2: Allocate confirmed appointments (sorted by slot start, then visit_id)
        confirmed_queue.sort(
            key=lambda item: (_slot_bounds(item[0].preferred_slot)[0], item[0].visit_id)
        )
        for visit, customer, interaction in confirmed_queue:
            details = _extract_repair_details(interaction)
            requested_slot = (
                (interaction.requested_slot if interaction else None)
                or _parse_slot_from_text(details.preferred_time_slot if details else None)
                or visit.preferred_slot
            )

            match = self._select_best_technician(
                technicians=technicians,
                appliance_type=visit.appliance_type,
                slot=requested_slot,
                appointment_date=target_date,
                target_location=customer.location,
                schedules=schedules,
                customer_map=customer_map,
            )
            if match is None:
                reason = (
                    f"No eligible technician available for {visit.appliance_type.value} "
                    f"at {requested_slot.value}."
                )
                unassigned_visits.append(
                    UnassignedVisit(
                        visit_id=visit.visit_id,
                        customer_id=customer.customer_id,
                        allocation_status=AllocationStatus.HUMAN_ESCALATION,
                        reason=reason,
                    )
                )
                escalations.append(
                    EscalationCase(
                        customer_id=customer.customer_id,
                        visit_id=visit.visit_id,
                        reason=reason,
                        source="no_eligible_technician",
                    )
                )
                continue

            best_tech, dist_km = match
            assignment = ScheduledAssignment(
                visit_id=visit.visit_id,
                customer_id=customer.customer_id,
                technician_id=best_tech.technician_id,
                appointment_date=target_date,
                time_slot=requested_slot,
                appliance_type=visit.appliance_type,
                allocation_status=AllocationStatus.SCHEDULED,
                decision_reason=(
                    f"Confirmed {visit.appliance_type.value} visit assigned to nearest eligible "
                    f"technician {best_tech.technician_id} ({dist_km:.2f} km)."
                ),
                distance_km=dist_km,
            )
            self._assign_to_schedule(schedules, best_tech, assignment)

        # Phase 3: Allocate rescheduling requests (only when customer specifies a slot)
        for visit, customer, interaction in reschedule_queue:
            details = _extract_repair_details(interaction)
            preferred_new_slot = (
                (interaction.requested_slot if interaction else None)
                or _parse_slot_from_text(details.preferred_time_slot if details else None)
            )

            if preferred_new_slot is None:
                reason = (
                    "Reschedule requested without a specified alternative slot; "
                    "customer must confirm an alternative time."
                )
                unassigned_visits.append(
                    UnassignedVisit(
                        visit_id=visit.visit_id,
                        customer_id=customer.customer_id,
                        allocation_status=AllocationStatus.PENDING_DETAILS,
                        reason=reason,
                    )
                )
                escalations.append(
                    EscalationCase(
                        customer_id=customer.customer_id,
                        visit_id=visit.visit_id,
                        reason=reason,
                        source="reschedule_pending_slot",
                    )
                )
                continue

            match = self._select_best_technician(
                technicians=technicians,
                appliance_type=visit.appliance_type,
                slot=preferred_new_slot,
                appointment_date=target_date,
                target_location=customer.location,
                schedules=schedules,
                customer_map=customer_map,
            )
            if match is not None:
                best_tech, dist_km = match
                assignment = ScheduledAssignment(
                    visit_id=visit.visit_id,
                    customer_id=customer.customer_id,
                    technician_id=best_tech.technician_id,
                    appointment_date=target_date,
                    time_slot=preferred_new_slot,
                    appliance_type=visit.appliance_type,
                    allocation_status=AllocationStatus.RESCHEDULED,
                    decision_reason=(
                        f"Rescheduled {visit.appliance_type.value} visit to {preferred_new_slot.value} "
                        f"with technician {best_tech.technician_id} ({dist_km:.2f} km)."
                    ),
                    distance_km=dist_km,
                )
                self._assign_to_schedule(schedules, best_tech, assignment)
            else:
                reason = (
                    f"Requested reschedule slot {preferred_new_slot.value} is unavailable "
                    f"for {visit.appliance_type.value}; requires customer follow-up or human review."
                )
                unassigned_visits.append(
                    UnassignedVisit(
                        visit_id=visit.visit_id,
                        customer_id=customer.customer_id,
                        allocation_status=AllocationStatus.HUMAN_ESCALATION,
                        reason=reason,
                    )
                )
                escalations.append(
                    EscalationCase(
                        customer_id=customer.customer_id,
                        visit_id=visit.visit_id,
                        reason=reason,
                        source="reschedule_unavailable",
                    )
                )

        # Phase 4: Process waiting list in strict FIFO queue_position order
        waiting_outcomes: list[WaitingListOutcome] = []
        for entry in sorted(waiting_list, key=lambda w: w.queue_position):
            if entry.waiting_status not in (
                WaitingListStatus.WAITING,
                WaitingListStatus.NOTIFIED,
            ):
                waiting_outcomes.append(
                    WaitingListOutcome(
                        customer_id=entry.customer_id,
                        queue_position=entry.queue_position,
                        allocation_status=AllocationStatus.UNASSIGNED,
                        reason=f"Waiting-list status is '{entry.waiting_status.value}'; skipped.",
                    )
                )
                continue

            interaction = interaction_map.get(entry.customer_id)
            safety_reason = _detect_safety_issue(interaction)
            if safety_reason is not None:
                waiting_outcomes.append(
                    WaitingListOutcome(
                        customer_id=entry.customer_id,
                        queue_position=entry.queue_position,
                        allocation_status=AllocationStatus.HUMAN_ESCALATION,
                        reason=safety_reason,
                    )
                )
                escalations.append(
                    EscalationCase(
                        customer_id=entry.customer_id,
                        reason=safety_reason,
                        source="safety",
                    )
                )
                continue

            appliance_type = interaction.appliance_type if interaction else None
            if appliance_type is None:
                waiting_outcomes.append(
                    WaitingListOutcome(
                        customer_id=entry.customer_id,
                        queue_position=entry.queue_position,
                        allocation_status=AllocationStatus.PENDING_DETAILS,
                        reason="Missing appliance repair details; route to Detail Agent before scheduling.",
                    )
                )
                continue

            details = _extract_repair_details(interaction)
            if details is not None and details.needs_clarification:
                waiting_outcomes.append(
                    WaitingListOutcome(
                        customer_id=entry.customer_id,
                        queue_position=entry.queue_position,
                        allocation_status=AllocationStatus.PENDING_DETAILS,
                        reason=details.clarification_reason
                        or "Repair details require clarification before scheduling.",
                    )
                )
                continue

            requested_slot = (
                (interaction.requested_slot if interaction else None)
                or _parse_slot_from_text(details.preferred_time_slot if details else None)
            )
            candidate_slots = (
                [requested_slot] if requested_slot is not None else list(TimeSlot)
            )

            best_overall: Optional[tuple[TimeSlot, Technician, float]] = None
            for candidate_slot in candidate_slots:
                match = self._select_best_technician(
                    technicians=technicians,
                    appliance_type=appliance_type,
                    slot=candidate_slot,
                    appointment_date=target_date,
                    target_location=entry.location,
                    schedules=schedules,
                    customer_map=customer_map,
                )
                if match is not None:
                    best_tech, dist_km = match
                    best_overall = (candidate_slot, best_tech, dist_km)
                    break

            if best_overall is None:
                waiting_outcomes.append(
                    WaitingListOutcome(
                        customer_id=entry.customer_id,
                        queue_position=entry.queue_position,
                        allocation_status=AllocationStatus.UNASSIGNED,
                        reason=(
                            f"No eligible technician slot available for {appliance_type.value}; "
                            "retained in waiting list."
                        ),
                    )
                )
                continue

            chosen_slot, chosen_tech, dist_km = best_overall
            assignment = ScheduledAssignment(
                visit_id=f"WAIT-{entry.customer_id}",
                customer_id=entry.customer_id,
                technician_id=chosen_tech.technician_id,
                appointment_date=target_date,
                time_slot=chosen_slot,
                appliance_type=appliance_type,
                allocation_status=AllocationStatus.WAITING_LIST_ASSIGNED,
                decision_reason=(
                    f"FIFO waiting-list position {entry.queue_position} assigned to "
                    f"{chosen_tech.technician_id} at {chosen_slot.value} ({dist_km:.2f} km)."
                ),
                distance_km=dist_km,
            )
            self._assign_to_schedule(schedules, chosen_tech, assignment)
            waiting_outcomes.append(
                WaitingListOutcome(
                    customer_id=entry.customer_id,
                    queue_position=entry.queue_position,
                    allocation_status=AllocationStatus.WAITING_LIST_ASSIGNED,
                    assigned_technician_id=chosen_tech.technician_id,
                    assigned_slot=chosen_slot,
                    reason=assignment.decision_reason,
                )
            )

        decision = ScheduleDecision(
            appointment_date=target_date,
            technician_schedules=schedules,
            unassigned_visits=unassigned_visits,
            waiting_list_outcomes=waiting_outcomes,
            escalations=escalations,
        )

        # Phase 5: Mandatory schedule validation before returning
        validation_errors = validate_schedule(
            decision,
            technicians=technicians,
            appointment_duration_minutes=self.appointment_duration_minutes,
            travel_buffer_minutes=self.travel_buffer_minutes,
            freed_slots_by_tech=freed_slots_by_tech,
        )
        decision.validation_errors = validation_errors
        decision.validation_passed = len(validation_errors) == 0
        if self.persistence_service is not None and decision.validation_passed:
            self.last_persistence_outcome = (
                self.persistence_service.persist_schedule_decision(decision)
            )
        return decision
