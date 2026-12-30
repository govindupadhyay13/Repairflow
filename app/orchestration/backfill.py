"""Automated FIFO waiting-list backfill coordinator."""

from __future__ import annotations

from contextlib import nullcontext
from datetime import datetime
from typing import Any, Callable, Optional
from uuid import uuid4
from zoneinfo import ZoneInfo

from app.agents.calling_agent import _is_opt_out
from app.agents.decision_agent import DecisionAgent, SAFETY_KEYWORDS, _parse_slot_from_text
from app.agents.detail_agent import DetailAgent
from app.config import settings
from app.repositories.postgres_repos import BackfillRepository
from app.schemas.backfill import (
    BackfillAttempt,
    BackfillOutcomeStatus,
    BackfillResult,
)
from app.schemas.call import CallEventType, CallLogEntry, CallSession
from app.schemas.customer import Customer, Language, WaitingListEntry, WaitingListStatus
from app.schemas.decision import CustomerInteractionInput
from app.schemas.details import RepairDetails
from app.schemas.state import CallStatus, CustomerChoice
from app.schemas.technician import Technician
from app.schemas.visit import ApplianceType, BookingStatus, ConfirmationStatus, TimeSlot, Visit
from app.services.persistence_service import PersistenceOutcome, PersistenceService
from app.services.telephony_simulator import SimulatedTelephonyProvider

BACKFILL_AVAILABILITY_PROMPTS: dict[Language, str] = {
    Language.ENGLISH: (
        "Hello! An appliance repair slot is available tomorrow at {slot}. "
        "Press 1 if you would like to take this slot, or 2 to decline."
    ),
    Language.HINDI: (
        "Namaste! Kal {slot} par ek repair slot khali hua hai. "
        "Agar aap yeh slot lena chahte hain to 1 dabayein, ya mana karne ke liye 2 dabayein."
    ),
}


def _infer_appliance_type(problem_text: Optional[str]) -> Optional[ApplianceType]:
    """Deterministically infer ApplianceType from problem text only when unambiguous."""
    if not problem_text:
        return None
    lower = problem_text.lower()
    keyword_map: tuple[tuple[str, ApplianceType], ...] = (
        ("washing machine", ApplianceType.WASHING_MACHINE),
        ("washer", ApplianceType.WASHING_MACHINE),
        ("refrigerator", ApplianceType.REFRIGERATOR),
        ("fridge", ApplianceType.REFRIGERATOR),
        ("air conditioner", ApplianceType.AIR_CONDITIONER),
        ("ac ", ApplianceType.AIR_CONDITIONER),
        ("ac,", ApplianceType.AIR_CONDITIONER),
        ("microwave", ApplianceType.MICROWAVE),
        ("dishwasher", ApplianceType.DISHWASHER),
        ("water purifier", ApplianceType.WATER_PURIFIER),
        ("ro ", ApplianceType.WATER_PURIFIER),
        ("television", ApplianceType.TELEVISION),
        ("tv ", ApplianceType.TELEVISION),
    )
    for kw, app_type in keyword_map:
        if kw in lower or lower.startswith(kw.strip()):
            return app_type
    return None


class WaitingListBackfillCoordinator:
    """Contacts waiting-list customers in FIFO order to fill a vacant visit."""

    def __init__(
        self,
        *,
        detail_agent: DetailAgent,
        decision_agent: DecisionAgent,
        persistence_service: Optional[PersistenceService] = None,
        now_fn: Optional[Callable[[], datetime]] = None,
        max_invalid_attempts: int = 3,
    ) -> None:
        if max_invalid_attempts < 1:
            raise ValueError("max_invalid_attempts must be at least 1.")
        self.detail_agent = detail_agent
        self.decision_agent = decision_agent
        self.persistence_service = persistence_service
        self._now_fn = now_fn or (lambda: datetime.now(ZoneInfo(settings.timezone)))
        self.max_invalid_attempts = max_invalid_attempts

    def _already_replaced(
        self, original_visit_id: str, existing_visits: list[Visit]
    ) -> bool:
        if any(v.replaces_visit_id == original_visit_id for v in existing_visits):
            return True
        if self.persistence_service is not None:
            with self.persistence_service._pg_session_factory() as session:
                if BackfillRepository(session).has_replacement_for_visit(original_visit_id):
                    return True
        return False

    def _already_contacted(
        self,
        original_visit_id: str,
        customer_id: str,
        prior_attempts: list[BackfillAttempt],
    ) -> bool:
        if any(
            a.original_visit_id == original_visit_id and a.customer_id == customer_id
            for a in prior_attempts
        ):
            return True
        if self.persistence_service is not None:
            with self.persistence_service._pg_session_factory() as session:
                if BackfillRepository(session).has_contacted_customer_for_visit(
                    original_visit_id, customer_id
                ):
                    return True
        return False

    def _record_attempt(
        self,
        attempt: BackfillAttempt,
        call_session: Optional[CallSession] = None,
    ) -> Optional[PersistenceOutcome]:
        if self.persistence_service is not None:
            return self.persistence_service.persist_backfill_attempt(
                attempt, call_session=call_session
            )
        return None

    def run_backfill(
        self,
        *,
        original_visit: Visit,
        waiting_list: list[WaitingListEntry],
        customers: list[Customer],
        existing_visits: list[Visit],
        technicians: list[Technician],
        backfill_inputs: dict[str, dict[str, Any]],
        prior_attempts: Optional[list[BackfillAttempt]] = None,
    ) -> tuple[BackfillResult, list[PersistenceOutcome]]:
        """Execute FIFO outreach and return (BackfillResult, persistence_outcomes)."""
        outcomes: list[PersistenceOutcome] = []
        attempts: list[BackfillAttempt] = []
        seen_prior = list(prior_attempts or [])

        lock_cm = (
            self.persistence_service.acquire_backfill_vacancy_lock(
                original_visit.visit_id
            )
            if self.persistence_service is not None
            else nullcontext(True)
        )
        with lock_cm as lock_acquired:
            if not lock_acquired:
                return (
                    BackfillResult(
                        original_visit_id=original_visit.visit_id,
                        status=BackfillOutcomeStatus.BACKFILL_FAILED,
                        reason=(
                            f"Backfill already in progress for visit '{original_visit.visit_id}' "
                            "by another worker."
                        ),
                    ),
                    outcomes,
                )

            return self._run_backfill_locked(
                original_visit=original_visit,
                waiting_list=waiting_list,
                customers=customers,
                existing_visits=existing_visits,
                technicians=technicians,
                backfill_inputs=backfill_inputs,
                prior_attempts=prior_attempts,
                outcomes=outcomes,
                attempts=attempts,
                seen_prior=seen_prior,
            )

    def _run_backfill_locked(
        self,
        *,
        original_visit: Visit,
        waiting_list: list[WaitingListEntry],
        customers: list[Customer],
        existing_visits: list[Visit],
        technicians: list[Technician],
        backfill_inputs: dict[str, dict[str, Any]],
        prior_attempts: Optional[list[BackfillAttempt]],
        outcomes: list[PersistenceOutcome],
        attempts: list[BackfillAttempt],
        seen_prior: list[BackfillAttempt],
    ) -> tuple[BackfillResult, list[PersistenceOutcome]]:
        if self._already_replaced(original_visit.visit_id, existing_visits):
            return (
                BackfillResult(
                    original_visit_id=original_visit.visit_id,
                    status=BackfillOutcomeStatus.BACKFILL_FAILED,
                    reason=(
                        f"Visit '{original_visit.visit_id}' already has a replacement; "
                        "skipping duplicate backfill."
                    ),
                ),
                outcomes,
            )

        customer_map = {c.customer_id: c for c in customers}
        last_pending_reason: Optional[str] = None

        for entry in sorted(waiting_list, key=lambda w: w.queue_position):
            if entry.waiting_status not in (
                WaitingListStatus.WAITING,
                WaitingListStatus.NOTIFIED,
            ):
                continue

            if self._already_contacted(
                original_visit.visit_id, entry.customer_id, seen_prior
            ):
                attempt = BackfillAttempt(
                    attempt_id=f"BFA-{uuid4().hex[:8].upper()}",
                    original_visit_id=original_visit.visit_id,
                    customer_id=entry.customer_id,
                    queue_position=entry.queue_position,
                    outcome="duplicate_skipped",
                    reason="Customer already contacted for this vacant visit.",
                    timestamp=self._now_fn(),
                )
                attempts.append(attempt)
                continue

            wl_customer = customer_map.get(entry.customer_id) or Customer(
                customer_id=entry.customer_id,
                name=entry.name,
                phone=entry.phone,
                location=entry.location,
            )

            # Check opt-out before dialing
            if wl_customer.contact_preferences.voice_call_opt_out:
                attempt = BackfillAttempt(
                    attempt_id=f"BFA-{uuid4().hex[:8].upper()}",
                    original_visit_id=original_visit.visit_id,
                    customer_id=entry.customer_id,
                    queue_position=entry.queue_position,
                    outcome="skipped_opt_out",
                    reason="Waiting-list customer has opted out of voice calls.",
                    timestamp=self._now_fn(),
                )
                attempts.append(attempt)
                p_out = self._record_attempt(attempt)
                if p_out is not None:
                    outcomes.append(p_out)
                continue

            sim_cfg = backfill_inputs.get(entry.customer_id, {})
            answered = bool(sim_cfg.get("answered", False))
            ivr_inputs = list(sim_cfg.get("ivr_inputs", []))
            detail_messages = list(sim_cfg.get("detail_messages", []))
            call_id = f"CALL-BF-{uuid4().hex[:8].upper()}"

            telephony = SimulatedTelephonyProvider(
                answered=answered,
                scripted_inputs=ivr_inputs,
                output_fn=lambda _: None,
            )
            call_session = CallSession(
                call_id=call_id,
                customer_id=entry.customer_id,
                visit_id=original_visit.visit_id,
                started_at=self._now_fn(),
            )

            if not telephony.ring(entry.phone):
                call_session.call_status = CallStatus.NO_ANSWER
                call_session.ended_at = self._now_fn()
                call_session.failure_reason = "Waiting-list customer did not answer."
                attempt = BackfillAttempt(
                    attempt_id=f"BFA-{uuid4().hex[:8].upper()}",
                    original_visit_id=original_visit.visit_id,
                    customer_id=entry.customer_id,
                    queue_position=entry.queue_position,
                    call_id=call_id,
                    outcome="no_answer",
                    reason=call_session.failure_reason,
                    timestamp=self._now_fn(),
                )
                attempts.append(attempt)
                p_out = self._record_attempt(attempt, call_session=call_session)
                if p_out is not None:
                    outcomes.append(p_out)
                continue

            # Bilingual IVR language selection with bounded retry policy
            consecutive_invalid = 0
            selected_lang: Optional[Language] = None
            opted_out_in_lang = False
            while consecutive_invalid < self.max_invalid_attempts:
                lang_prompt = "For Hindi, press 1. For English, press 2."
                lang_input = (telephony.prompt_input(lang_prompt) or "").strip()
                if _is_opt_out(lang_input):
                    wl_customer.contact_preferences.voice_call_opt_out = True
                    call_session.call_status = CallStatus.OPTED_OUT
                    call_session.customer_choice = CustomerChoice.OPT_OUT
                    call_session.ended_at = self._now_fn()
                    attempt = BackfillAttempt(
                        attempt_id=f"BFA-{uuid4().hex[:8].upper()}",
                        original_visit_id=original_visit.visit_id,
                        customer_id=entry.customer_id,
                        queue_position=entry.queue_position,
                        call_id=call_id,
                        outcome="skipped_opt_out",
                        reason="Customer opted out during backfill IVR.",
                        timestamp=self._now_fn(),
                    )
                    attempts.append(attempt)
                    p_out = self._record_attempt(attempt, call_session=call_session)
                    if p_out is not None:
                        outcomes.append(p_out)
                    opted_out_in_lang = True
                    break
                if lang_input in {"1", "2"}:
                    selected_lang = (
                        Language.HINDI if lang_input == "1" else Language.ENGLISH
                    )
                    break

                consecutive_invalid += 1
                call_session.invalid_attempts = consecutive_invalid
                call_session.conversation_history.append(
                    CallLogEntry(
                        call_id=call_id,
                        customer_id=entry.customer_id,
                        visit_id=original_visit.visit_id,
                        timestamp=self._now_fn(),
                        event_type=CallEventType.INVALID_LANGUAGE_KEY,
                        customer_input=lang_input or "<empty>",
                        system_response="Invalid language selection. Please press 1 for Hindi or 2 for English.",
                        call_status=CallStatus.IN_PROGRESS,
                    )
                )

            if opted_out_in_lang:
                continue

            if selected_lang is None:
                call_session.call_status = CallStatus.FAILED
                call_session.ended_at = self._now_fn()
                call_session.failure_reason = (
                    "Maximum invalid IVR attempts reached during language selection."
                )
                call_session.conversation_history.append(
                    CallLogEntry(
                        call_id=call_id,
                        customer_id=entry.customer_id,
                        visit_id=original_visit.visit_id,
                        timestamp=self._now_fn(),
                        event_type=CallEventType.MAX_INVALID_ATTEMPTS,
                        system_response=call_session.failure_reason,
                        call_status=CallStatus.FAILED,
                    )
                )
                attempt = BackfillAttempt(
                    attempt_id=f"BFA-{uuid4().hex[:8].upper()}",
                    original_visit_id=original_visit.visit_id,
                    customer_id=entry.customer_id,
                    queue_position=entry.queue_position,
                    call_id=call_id,
                    outcome="invalid_input",
                    reason=call_session.failure_reason,
                    timestamp=self._now_fn(),
                )
                attempts.append(attempt)
                p_out = self._record_attempt(attempt, call_session=call_session)
                if p_out is not None:
                    outcomes.append(p_out)
                continue

            call_session.selected_language = selected_lang
            avail_prompt = BACKFILL_AVAILABILITY_PROMPTS[selected_lang].format(
                slot=original_visit.preferred_slot.value
            )
            call_session.conversation_history.append(
                CallLogEntry(
                    call_id=call_id,
                    customer_id=entry.customer_id,
                    visit_id=original_visit.visit_id,
                    timestamp=self._now_fn(),
                    event_type=CallEventType.GREETING_PLAYED,
                    system_response=avail_prompt,
                    selected_language=selected_lang,
                    call_status=CallStatus.IN_PROGRESS,
                )
            )

            accept_input: Optional[str] = None
            opted_out_in_avail = False
            while consecutive_invalid < self.max_invalid_attempts:
                raw_accept = (telephony.prompt_input(avail_prompt) or "").strip()
                if _is_opt_out(raw_accept):
                    wl_customer.contact_preferences.voice_call_opt_out = True
                    call_session.call_status = CallStatus.OPTED_OUT
                    call_session.customer_choice = CustomerChoice.OPT_OUT
                    call_session.ended_at = self._now_fn()
                    attempt = BackfillAttempt(
                        attempt_id=f"BFA-{uuid4().hex[:8].upper()}",
                        original_visit_id=original_visit.visit_id,
                        customer_id=entry.customer_id,
                        queue_position=entry.queue_position,
                        call_id=call_id,
                        outcome="skipped_opt_out",
                        reason="Customer opted out during backfill availability prompt.",
                        timestamp=self._now_fn(),
                    )
                    attempts.append(attempt)
                    p_out = self._record_attempt(attempt, call_session=call_session)
                    if p_out is not None:
                        outcomes.append(p_out)
                    opted_out_in_avail = True
                    break
                if raw_accept in {"1", "2"}:
                    accept_input = raw_accept
                    break

                consecutive_invalid += 1
                call_session.invalid_attempts = consecutive_invalid
                call_session.conversation_history.append(
                    CallLogEntry(
                        call_id=call_id,
                        customer_id=entry.customer_id,
                        visit_id=original_visit.visit_id,
                        timestamp=self._now_fn(),
                        event_type=CallEventType.INVALID_APPOINTMENT_KEY,
                        customer_input=raw_accept or "<empty>",
                        system_response="Invalid input. Please press 1 to accept or 2 to decline.",
                        selected_language=selected_lang,
                        call_status=CallStatus.IN_PROGRESS,
                    )
                )

            if opted_out_in_avail:
                continue

            if accept_input is None:
                call_session.call_status = CallStatus.FAILED
                call_session.ended_at = self._now_fn()
                call_session.failure_reason = (
                    "Maximum invalid IVR attempts reached during availability selection."
                )
                call_session.conversation_history.append(
                    CallLogEntry(
                        call_id=call_id,
                        customer_id=entry.customer_id,
                        visit_id=original_visit.visit_id,
                        timestamp=self._now_fn(),
                        event_type=CallEventType.MAX_INVALID_ATTEMPTS,
                        system_response=call_session.failure_reason,
                        selected_language=selected_lang,
                        call_status=CallStatus.FAILED,
                    )
                )
                attempt = BackfillAttempt(
                    attempt_id=f"BFA-{uuid4().hex[:8].upper()}",
                    original_visit_id=original_visit.visit_id,
                    customer_id=entry.customer_id,
                    queue_position=entry.queue_position,
                    call_id=call_id,
                    outcome="invalid_input",
                    reason=call_session.failure_reason,
                    timestamp=self._now_fn(),
                )
                attempts.append(attempt)
                p_out = self._record_attempt(attempt, call_session=call_session)
                if p_out is not None:
                    outcomes.append(p_out)
                continue

            if accept_input == "2":
                call_session.call_status = CallStatus.COMPLETED
                call_session.customer_choice = CustomerChoice.CANCEL
                call_session.ended_at = self._now_fn()
                attempt = BackfillAttempt(
                    attempt_id=f"BFA-{uuid4().hex[:8].upper()}",
                    original_visit_id=original_visit.visit_id,
                    customer_id=entry.customer_id,
                    queue_position=entry.queue_position,
                    call_id=call_id,
                    outcome="declined",
                    reason="Waiting-list customer declined the vacant slot.",
                    timestamp=self._now_fn(),
                )
                attempts.append(attempt)
                p_out = self._record_attempt(attempt, call_session=call_session)
                if p_out is not None:
                    outcomes.append(p_out)
                continue

            # Accepted: collect repair details via DetailAgent
            call_session.call_status = CallStatus.COMPLETED
            call_session.customer_choice = CustomerChoice.CONFIRM
            call_session.ended_at = self._now_fn()

            repair_state = self.detail_agent.create_initial_state(
                wl_customer, call_session
            )
            current_details: Optional[RepairDetails] = None
            last_detail_result = None
            safety_hit: Optional[str] = None

            for msg in detail_messages:
                for kw in SAFETY_KEYWORDS:
                    if kw in msg.lower():
                        safety_hit = f"Safety-critical issue reported ('{kw}') during backfill."
                        break
                last_detail_result = self.detail_agent.process_turn(
                    state=repair_state,
                    customer_message=msg,
                    current_details=current_details,
                    call_session=call_session,
                )
                current_details = last_detail_result.repair_details
                repair_state = last_detail_result.state

            if safety_hit is not None:
                attempt = BackfillAttempt(
                    attempt_id=f"BFA-{uuid4().hex[:8].upper()}",
                    original_visit_id=original_visit.visit_id,
                    customer_id=entry.customer_id,
                    queue_position=entry.queue_position,
                    call_id=call_id,
                    outcome="safety_escalation",
                    reason=safety_hit,
                    timestamp=self._now_fn(),
                )
                attempts.append(attempt)
                p_out = self._record_attempt(attempt, call_session=call_session)
                if p_out is not None:
                    outcomes.append(p_out)
                return (
                    BackfillResult(
                        original_visit_id=original_visit.visit_id,
                        status=BackfillOutcomeStatus.HUMAN_ESCALATION,
                        attempts=attempts,
                        reason=safety_hit,
                    ),
                    outcomes,
                )

            if (
                last_detail_result is None
                or not last_detail_result.is_complete
                or current_details is None
                or current_details.needs_clarification
                or current_details.available_on_appointment_date is False
            ):
                reason = (
                    (current_details.clarification_reason if current_details else None)
                    or "Waiting-list customer provided incomplete or ambiguous repair details."
                )
                last_pending_reason = reason
                outcome_label = (
                    "ambiguous_time"
                    if current_details
                    and current_details.clarification_reason
                    and "preferred_time_slot" in current_details.missing_fields
                    else "incomplete_details"
                )
                attempt = BackfillAttempt(
                    attempt_id=f"BFA-{uuid4().hex[:8].upper()}",
                    original_visit_id=original_visit.visit_id,
                    customer_id=entry.customer_id,
                    queue_position=entry.queue_position,
                    call_id=call_id,
                    outcome=outcome_label,
                    reason=reason,
                    timestamp=self._now_fn(),
                )
                attempts.append(attempt)
                p_out = self._record_attempt(attempt, call_session=call_session)
                if p_out is not None:
                    outcomes.append(p_out)
                continue

            appliance_type = (
                current_details.appliance_type
                or _infer_appliance_type(current_details.appliance_problem)
            )
            if appliance_type is None:
                reason = "Unable to determine appliance_type from customer details."
                last_pending_reason = reason
                attempt = BackfillAttempt(
                    attempt_id=f"BFA-{uuid4().hex[:8].upper()}",
                    original_visit_id=original_visit.visit_id,
                    customer_id=entry.customer_id,
                    queue_position=entry.queue_position,
                    call_id=call_id,
                    outcome="incomplete_details",
                    reason=reason,
                    timestamp=self._now_fn(),
                )
                attempts.append(attempt)
                p_out = self._record_attempt(attempt, call_session=call_session)
                if p_out is not None:
                    outcomes.append(p_out)
                continue

            requested_slot = (
                _parse_slot_from_text(current_details.preferred_time_slot)
                or original_visit.preferred_slot
            )
            replacement_visit_id = f"VIS-BF-{original_visit.visit_id}-{entry.customer_id}"
            candidate_visit = Visit(
                visit_id=replacement_visit_id,
                customer_id=entry.customer_id,
                appointment_date=original_visit.appointment_date,
                preferred_slot=requested_slot,
                technician_id=None,
                appliance_type=appliance_type,
                booking_status=BookingStatus.CONFIRMED,
                confirmation_status=ConfirmationStatus.CONFIRMED,
                replaces_visit_id=original_visit.visit_id,
            )

            # Validate scheduling via DecisionAgent (does not schedule if no skill/slot)
            candidate_decision = self.decision_agent.generate_schedule(
                customers=[wl_customer],
                visits=[candidate_visit],
                technicians=technicians,
                waiting_list=[],
                interactions={
                    replacement_visit_id: CustomerInteractionInput(
                        customer_id=entry.customer_id,
                        visit_id=replacement_visit_id,
                        call_session=call_session,
                        detail_result=last_detail_result,
                        repair_details=current_details,
                        appliance_type=appliance_type,
                        requested_slot=requested_slot,
                    )
                },
                appointment_date=original_visit.appointment_date,
            )

            assigned_tech_id: Optional[str] = None
            assigned_slot: Optional[TimeSlot] = None
            for tid, sched in candidate_decision.technician_schedules.items():
                if sched.assignments:
                    assigned_tech_id = tid
                    assigned_slot = sched.assignments[0].time_slot
                    break

            if assigned_tech_id is None or not candidate_decision.validation_passed:
                has_skill = any(appliance_type in t.skills for t in technicians)
                outcome_label = (
                    "slot_unavailable" if has_skill else "no_eligible_technician"
                )
                reason = (
                    candidate_decision.escalations[0].reason
                    if candidate_decision.escalations
                    else f"No eligible technician/slot for {appliance_type.value} at {requested_slot.value}."
                )
                attempt = BackfillAttempt(
                    attempt_id=f"BFA-{uuid4().hex[:8].upper()}",
                    original_visit_id=original_visit.visit_id,
                    customer_id=entry.customer_id,
                    queue_position=entry.queue_position,
                    call_id=call_id,
                    outcome=outcome_label,
                    reason=reason,
                    timestamp=self._now_fn(),
                )
                attempts.append(attempt)
                p_out = self._record_attempt(attempt, call_session=call_session)
                if p_out is not None:
                    outcomes.append(p_out)
                continue

            # Persist replacement atomically before marking waiting_status = SCHEDULED
            attempt = BackfillAttempt(
                attempt_id=f"BFA-{uuid4().hex[:8].upper()}",
                original_visit_id=original_visit.visit_id,
                customer_id=entry.customer_id,
                queue_position=entry.queue_position,
                call_id=call_id,
                outcome="scheduled",
                reason=f"Scheduled replacement {replacement_visit_id} with {assigned_tech_id}.",
                replacement_visit_id=replacement_visit_id,
                timestamp=self._now_fn(),
            )
            if self.persistence_service is not None:
                p_out = self.persistence_service.persist_backfill_replacement(
                    replacement_visit=candidate_visit,
                    schedule_decision=candidate_decision,
                    attempt=attempt,
                    call_session=call_session,
                    details_result=last_detail_result,
                )
                outcomes.append(p_out)
                if not p_out.postgres_ok:
                    return (
                        BackfillResult(
                            original_visit_id=original_visit.visit_id,
                            status=BackfillOutcomeStatus.BACKFILL_FAILED,
                            attempts=[*attempts, attempt],
                            reason="; ".join(p_out.errors),
                        ),
                        outcomes,
                    )

            entry.waiting_status = WaitingListStatus.SCHEDULED
            attempts.append(attempt)
            return (
                BackfillResult(
                    original_visit_id=original_visit.visit_id,
                    status=BackfillOutcomeStatus.REPLACEMENT_SCHEDULED,
                    replacement_visit=candidate_visit,
                    assigned_technician_id=assigned_tech_id,
                    assigned_slot=assigned_slot,
                    attempts=attempts,
                    reason=attempt.reason or "Replacement scheduled.",
                ),
                outcomes,
            )

        if last_pending_reason is not None:
            return (
                BackfillResult(
                    original_visit_id=original_visit.visit_id,
                    status=BackfillOutcomeStatus.PENDING_DETAILS,
                    attempts=attempts,
                    reason=last_pending_reason,
                ),
                outcomes,
            )

        return (
            BackfillResult(
                original_visit_id=original_visit.visit_id,
                status=BackfillOutcomeStatus.WAITING_LIST_EXHAUSTED,
                attempts=attempts,
                reason="All eligible waiting-list customers declined, did not answer, or could not be scheduled.",
            ),
            outcomes,
        )
