"""Level 7 LangGraph multi-agent orchestration for RepairFlow AI."""

from __future__ import annotations

import logging
import os
import re
from datetime import datetime
from typing import Any, Callable, Optional
from zoneinfo import ZoneInfo

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from pydantic import ValidationError

from app.agents.calling_agent import CallingAgent, OUTCOME_MESSAGES, _is_opt_out
from app.agents.decision_agent import DecisionAgent, SAFETY_KEYWORDS
from app.agents.detail_agent import DetailAgent
from app.agents.knowledge_agent import KnowledgeAgent, KnowledgeAnswerGenerator
from app.config import Settings, settings
from app.orchestration.backfill import WaitingListBackfillCoordinator

logger = logging.getLogger("repairflow.workflow")
from app.repositories.mongo_repos import (
    AgentDecisionLogRepository,
    HumanEscalationRepository,
)
from app.schemas.backfill import BackfillOutcomeStatus
from app.schemas.customer import Customer, Language
from app.schemas.decision import AllocationStatus, CustomerInteractionInput
from app.schemas.details import RepairDetails
from app.schemas.graph_state import (
    HumanDecision,
    HumanDecisionAction,
    RepairGraphState,
)
from app.schemas.state import CallStatus, ConversationTurn, CustomerChoice
from app.schemas.technician import Technician
from app.schemas.visit import BookingStatus, ConfirmationStatus, TimeSlot, Visit
from app.services.call_logger import CallLogger
from app.services.llm_client import DetailExtractor
from app.services.persistence_service import PersistenceOutcome, PersistenceService
from app.services.rag_service import KnowledgeRetriever
from app.services.telephony_simulator import SimulatedTelephonyProvider

QUESTION_STARTERS: tuple[str, ...] = (
    "what ",
    "how ",
    "when ",
    "where ",
    "which ",
    "who ",
    "can i ",
    "do you ",
    "is there ",
    "are there ",
    "kya ",
    "kitna ",
    "kitne ",
    "kaise ",
    "kab ",
)

QUESTION_KEYWORDS: tuple[str, ...] = (
    "price",
    "cost",
    "charge",
    "charges",
    "fee",
    "warranty",
    "payment",
    "upi",
    "coverage",
)


def is_customer_question(message: str) -> bool:
    """Heuristically detect whether a customer message asks a FAQ/price question."""
    cleaned = message.strip().lower()
    if not cleaned:
        return False
    if "?" in cleaned:
        return True
    if any(cleaned.startswith(prefix) for prefix in QUESTION_STARTERS):
        return True
    return any(word in cleaned.split() for word in QUESTION_KEYWORDS)


def configure_langsmith_env(app_settings: Optional[Settings] = None) -> bool:
    """Apply LangSmith tracing env vars using setdefault without exposing keys.

    Returns True when tracing is active and credentials are present, False otherwise.
    """
    active = app_settings or settings
    if not active.langsmith_tracing:
        return False

    if (
        not active.langsmith_api_key
        or active.langsmith_api_key == "your_langsmith_api_key_here"
    ):
        logger.warning(
            "LANGSMITH_TRACING is enabled, but LANGSMITH_API_KEY is missing; "
            "skipping LangSmith tracing."
        )
        return False

    os.environ.setdefault("LANGSMITH_TRACING", "true")
    os.environ.setdefault("LANGSMITH_API_KEY", active.langsmith_api_key)
    os.environ.setdefault("LANGSMITH_PROJECT", active.langsmith_project)
    os.environ.setdefault("LANGSMITH_ENDPOINT", active.langsmith_endpoint)
    if active.langsmith_workspace_id:
        os.environ.setdefault("LANGSMITH_WORKSPACE_ID", active.langsmith_workspace_id)
    return True


def _record_persistence(
    outcome: Optional[PersistenceOutcome],
    label: str,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Convert a PersistenceOutcome into state updates without failing the workflow."""
    if outcome is None:
        return [], []
    entry = {
        "stage": label,
        "postgres_ok": outcome.postgres_ok,
        "mongo_ok": outcome.mongo_ok,
        "fully_persisted": outcome.fully_persisted,
        "errors": list(outcome.errors),
    }
    return [entry], list(outcome.errors)


_NOT_HOME_PHRASES = (
    "not at home",
    "not be home",
    "not home",
    "won't be home",
    "wont be home",
    "away from home",
    "out of town",
    "ghar par nahi",
    "ghar pe nahi",
)


def _is_not_home_without_slot(
    customer_msg: str,
    details: RepairDetails,
    intent_revised: bool,
) -> bool:
    """Return True when a confirmed customer says they are not home and gives no new slot."""
    if details.preferred_time_slot:
        return False
    lower = customer_msg.lower()
    if any(phrase in lower for phrase in _NOT_HOME_PHRASES):
        return True
    return intent_revised and details.intent_revision == CustomerChoice.RESCHEDULE


def _normalize_requested_slot(
    slot_text: Optional[str], raw_message: str = ""
) -> Optional[TimeSlot]:
    """Map exact TimeSlot values or common 12h/24h time ranges to TimeSlot."""
    combined = f"{slot_text or ''} {raw_message}".lower()
    for slot in TimeSlot:
        if slot.value in combined:
            return slot
    patterns: tuple[tuple[str, TimeSlot], ...] = (
        (r"\b(?:9|09)(?::00)?\s*(?:am)?\s*(?:-|to)\s*11(?::00)?\s*(?:am)?\b", TimeSlot.MORNING_EARLY),
        (r"\b11(?::00)?\s*(?:am)?\s*(?:-|to)\s*(?:1|01|13)(?::00)?\s*(?:pm)?\b", TimeSlot.MORNING_LATE),
        (r"\b(?:1|01|13)(?::00)?\s*(?:pm)?\s*(?:-|to)\s*(?:3|03|15)(?::00)?\s*(?:pm)?\b", TimeSlot.MIDDAY),
        (r"\b(?:2|02|14)(?::00)?\s*(?:pm)?\s*(?:-|to)\s*(?:4|04|16)(?::00)?\s*(?:pm)?\b", TimeSlot.AFTERNOON),
        (r"\b(?:4|04|16)(?::00)?\s*(?:pm)?\s*(?:-|to)\s*(?:6|06|18)(?::00)?\s*(?:pm)?\b", TimeSlot.EVENING_EARLY),
        (r"\b(?:6|06|18)(?::00)?\s*(?:pm)?\s*(?:-|to)\s*(?:8|08|20)(?::00)?\s*(?:pm)?\b", TimeSlot.EVENING_LATE),
    )
    for pat, slot in patterns:
        if re.search(pat, combined):
            return slot
    return None


_VAGUE_TIME_PHRASES = (
    "after lunch",
    "before lunch",
    "sometime",
    "anytime",
    "any time",
    "whenever",
    "later",
    "baad mein",
    "dopahar",
)


def _has_vague_time_without_concrete_slot(
    slot_text: Optional[str], raw_message: str
) -> bool:
    """Return True when customer gives a vague time (e.g. 'after lunch') without a concrete slot."""
    if _normalize_requested_slot(slot_text, raw_message) is not None:
        return False
    combined = f"{slot_text or ''} {raw_message}".lower()
    return any(phrase in combined for phrase in _VAGUE_TIME_PHRASES)


def get_slot_availability(
    visit: Visit,
    technicians: list[Technician],
    existing_visits: Optional[list[Visit]] = None,
) -> tuple[list[TimeSlot], list[TimeSlot]]:
    """Return (available_slots, booked_or_unavailable_slots) for visit's appliance."""
    eligible = [t for t in technicians if visit.appliance_type in t.skills]
    booked_by_others = {
        v.preferred_slot
        for v in (existing_visits or [])
        if v.visit_id != visit.visit_id
        and v.appointment_date == visit.appointment_date
        and v.appliance_type == visit.appliance_type
        and v.booking_status in (BookingStatus.CONFIRMED, BookingStatus.SCHEDULED)
    }
    available_set: set[TimeSlot] = set()
    for tech in eligible:
        for slot in tech.available_slots:
            if slot not in booked_by_others:
                available_set.add(slot)
    available = [s for s in TimeSlot if s in available_set]
    booked = [s for s in TimeSlot if s not in available_set]
    return available, booked


def build_repairflow_graph(
    *,
    detail_extractor: Optional[DetailExtractor] = None,
    knowledge_retriever: Optional[KnowledgeRetriever] = None,
    knowledge_generator: Optional[KnowledgeAnswerGenerator] = None,
    persistence_service: Optional[PersistenceService] = None,
    mongo_db: Optional[Any] = None,
    call_logger: Optional[CallLogger] = None,
    checkpointer: Optional[Any] = None,
    now_fn: Optional[Callable[[], datetime]] = None,
    similarity_threshold: Optional[float] = None,
) -> Any:
    """Build and compile the RepairFlow AI LangGraph StateGraph."""
    configure_langsmith_env()

    effective_now = now_fn or (lambda: datetime.now(ZoneInfo(settings.timezone)))
    effective_mongo = (
        mongo_db
        if mongo_db is not None
        else (
            getattr(persistence_service, "_mongo_db", None)
            if persistence_service is not None
            else None
        )
    )

    detail_agent = DetailAgent(
        extractor=detail_extractor,
        now_fn=effective_now,
        persistence_service=persistence_service,
    )
    knowledge_agent = KnowledgeAgent(
        retriever=knowledge_retriever,
        generator=knowledge_generator,
        similarity_threshold=similarity_threshold,
        persistence_service=persistence_service,
    )
    decision_agent = DecisionAgent(persistence_service=persistence_service)
    backfill_coordinator = WaitingListBackfillCoordinator(
        detail_agent=detail_agent,
        decision_agent=decision_agent,
        persistence_service=persistence_service,
        now_fn=effective_now,
    )

    # ------------------------------------------------------------------
    # Graph Nodes
    # ------------------------------------------------------------------
    def calling_node(state: RepairGraphState) -> dict[str, Any]:
        customer = state.get("customer")
        visit = state.get("visit")
        if customer is None or visit is None:
            reason = "Missing customer or visit record; cannot initiate workflow."
            return {
                "workflow_status": "failed",
                "human_escalation_required": True,
                "human_escalation_reason": reason,
                "human_escalation_source": "calling_node",
                "errors": [reason],
                "execution_history": ["calling_node"],
            }

        telephony = SimulatedTelephonyProvider(
            answered=state.get("calling_answered", True),
            scripted_inputs=state.get("calling_inputs", []),
            output_fn=lambda _: None,
        )
        calling_agent = CallingAgent(
            telephony=telephony,
            call_logger=call_logger or CallLogger(),
            now_fn=effective_now,
            persistence_service=persistence_service,
        )
        try:
            session = calling_agent.run_call(
                customer=customer,
                visit=visit,
                call_id=state.get("call_id"),
            )
        except Exception as exc:
            reason = f"CallingAgent node error: {exc}"
            return {
                "workflow_status": "failed",
                "human_escalation_required": True,
                "human_escalation_reason": reason,
                "human_escalation_source": "calling_node",
                "errors": [reason],
                "execution_history": ["calling_node"],
            }

        p_entries, p_errors = _record_persistence(
            calling_agent.last_persistence_outcome, "calling"
        )
        turns = [
            ConversationTurn(
                role="assistant" if e.system_response else "customer",
                content=e.system_response or e.customer_input or e.event_type.value,
                timestamp=e.timestamp,
            )
            for e in session.conversation_history
        ]

        escalate = session.call_status in (
            CallStatus.FAILED,
            CallStatus.SKIPPED_OUTSIDE_WINDOW,
        )

        # Synchronize visit confirmation_status and booking_status with CallingAgent outcome
        updated_visit = visit
        if session.customer_choice == CustomerChoice.CONFIRM:
            updated_visit = visit.model_copy(
                update={
                    "confirmation_status": ConfirmationStatus.CONFIRMED,
                    "booking_status": BookingStatus.CONFIRMED,
                }
            )
        elif session.customer_choice == CustomerChoice.CANCEL:
            updated_visit = visit.model_copy(
                update={
                    "confirmation_status": ConfirmationStatus.DECLINED,
                    "booking_status": BookingStatus.CANCELLED,
                }
            )
        elif session.customer_choice == CustomerChoice.RESCHEDULE:
            updated_visit = visit.model_copy(
                update={
                    "confirmation_status": ConfirmationStatus.RESCHEDULE_REQUESTED,
                    "booking_status": BookingStatus.RESCHEDULED,
                }
            )
        elif session.call_status == CallStatus.NO_ANSWER:
            updated_visit = visit.model_copy(
                update={"confirmation_status": ConfirmationStatus.UNREACHABLE}
            )

        repair_state = detail_agent.create_initial_state(customer, session)

        # Persist synchronized visit status if PersistenceService is configured
        if persistence_service is not None:
            extra_outcome = persistence_service.persist_call_outcome(
                customer, session, visit=updated_visit
            )
            p_entries, p_errors = _record_persistence(extra_outcome, "calling")

        return {
            "call_id": session.call_id,
            "visit": updated_visit,
            "call_session": session,
            "repair_state": repair_state,
            "conversation_history": turns,
            "workflow_status": "calling_completed",
            "human_escalation_required": escalate,
            "human_escalation_reason": session.failure_reason if escalate else None,
            "human_escalation_source": "calling_agent" if escalate else None,
            "persistence_outcomes": p_entries,
            "errors": p_errors,
            "execution_history": ["calling_node"],
        }

    def detail_node(state: RepairGraphState) -> dict[str, Any]:
        messages = state.get("customer_messages", [])
        cursor = state.get("message_cursor", 0)
        if cursor >= len(messages):
            return {
                "workflow_status": "details_reviewed",
                "execution_history": ["detail_node"],
            }

        customer_msg = messages[cursor]
        customer = state.get("customer")
        call_session = state.get("call_session")
        repair_state = state.get("repair_state")
        if repair_state is None and customer is not None and call_session is not None:
            repair_state = detail_agent.create_initial_state(customer, call_session)

        if repair_state is None:
            reason = "Cannot run DetailAgent without RepairState."
            return {
                "message_cursor": cursor + 1,
                "workflow_status": "failed",
                "human_escalation_required": True,
                "human_escalation_reason": reason,
                "human_escalation_source": "detail_node",
                "errors": [reason],
                "execution_history": ["detail_node"],
            }

        if _is_opt_out(customer_msg):
            now = effective_now()
            lang = (
                call_session.selected_language
                if call_session is not None and call_session.selected_language is not None
                else Language.ENGLISH
            )
            opt_out_reply = OUTCOME_MESSAGES[(lang, CustomerChoice.OPT_OUT)]
            updated_customer = (
                customer.model_copy(
                    update={
                        "contact_preferences": customer.contact_preferences.model_copy(
                            update={"voice_call_opt_out": True}
                        )
                    }
                )
                if customer is not None
                else None
            )
            if call_session is not None:
                call_session.call_status = CallStatus.OPTED_OUT
                call_session.customer_choice = CustomerChoice.OPT_OUT
                call_session.ended_at = now
            repair_state.call_status = CallStatus.OPTED_OUT
            repair_state.customer_choice = CustomerChoice.OPT_OUT
            turns = [
                ConversationTurn(role="customer", content=customer_msg, timestamp=now),
                ConversationTurn(role="assistant", content=opt_out_reply, timestamp=now),
            ]
            p_entries: list[dict[str, Any]] = []
            p_errors: list[str] = []
            if (
                persistence_service is not None
                and updated_customer is not None
                and call_session is not None
            ):
                p_out = persistence_service.persist_call_outcome(
                    updated_customer, call_session, visit=state.get("visit")
                )
                p_entries, p_errors = _record_persistence(p_out, "opt_out")
            return {
                "message_cursor": len(messages),
                "customer": updated_customer,
                "call_session": call_session,
                "repair_state": repair_state,
                "conversation_history": turns,
                "workflow_status": "opted_out",
                "human_escalation_required": False,
                "persistence_outcomes": p_entries,
                "errors": p_errors,
                "execution_history": ["detail_node"],
            }

        previous_details = state.get("repair_details")
        result = detail_agent.process_turn(
            state=repair_state,
            customer_message=customer_msg,
            current_details=previous_details,
            call_session=call_session,
        )
        p_entries, p_errors = _record_persistence(
            detail_agent.last_persistence_outcome, "detail"
        )

        new_turns = result.state.conversation_history[-2:]
        errors = list(p_errors)
        escalate = False
        esc_reason: Optional[str] = None
        esc_source: Optional[str] = None

        if result.error:
            errors.append(f"DetailAgent error: {result.error}")
            escalate = True
            esc_reason = f"Detail extraction failed: {result.error}"
            esc_source = "detail_agent"

        lower_msg = customer_msg.lower()
        for kw in SAFETY_KEYWORDS:
            if kw in lower_msg or (
                result.repair_details.appliance_problem
                and kw in result.repair_details.appliance_problem.lower()
            ):
                escalate = True
                esc_reason = (
                    f"Safety-critical issue reported ('{kw}'); requires human review."
                )
                esc_source = "safety"
                break

        updated_visit = state.get("visit")
        if (
            updated_visit is not None
            and _is_not_home_without_slot(
                customer_msg, result.repair_details, result.intent_revised
            )
        ):
            now = effective_now()
            lang = (
                call_session.selected_language
                if call_session is not None and call_session.selected_language is not None
                else Language.ENGLISH
            )
            cancel_notice = (
                "Aap ghar par nahi honge, isliye kal ki repair visit cancel kar di gayi hai. "
                "Technician nahi bheja jayega. Namaste."
                if lang == Language.HINDI
                else "Since you will not be at home, your repair appointment for tomorrow has been cancelled. "
                "No technician will be dispatched. Goodbye."
            )
            updated_visit = updated_visit.model_copy(
                update={
                    "confirmation_status": ConfirmationStatus.DECLINED,
                    "booking_status": BookingStatus.CANCELLED,
                }
            )
            if call_session is not None:
                call_session.customer_choice = CustomerChoice.CANCEL
                call_session.ended_at = now
            result.state.customer_choice = CustomerChoice.CANCEL
            cancel_turns = [
                ConversationTurn(role="customer", content=customer_msg, timestamp=now),
                ConversationTurn(role="assistant", content=cancel_notice, timestamp=now),
            ]
            if persistence_service is not None and customer is not None and call_session is not None:
                p_out = persistence_service.persist_call_outcome(
                    customer, call_session, visit=updated_visit
                )
                extra_entries, extra_errors = _record_persistence(p_out, "cancel_not_home")
                p_entries.extend(extra_entries)
                errors.extend(extra_errors)
            return {
                "message_cursor": len(messages),
                "visit": updated_visit,
                "call_session": call_session,
                "repair_state": result.state,
                "detail_result": result,
                "repair_details": result.repair_details,
                "conversation_history": cancel_turns,
                "workflow_status": "cancelled_not_home",
                "human_escalation_required": False,
                "human_escalation_reason": None,
                "human_escalation_source": None,
                "persistence_outcomes": p_entries,
                "errors": errors,
                "execution_history": ["detail_node"],
            }

        if (
            updated_visit is not None
            and result.intent_revised
            and result.state.customer_choice == CustomerChoice.RESCHEDULE
        ):
            updated_visit = updated_visit.model_copy(
                update={
                    "confirmation_status": ConfirmationStatus.RESCHEDULE_REQUESTED,
                    "booking_status": BookingStatus.RESCHEDULED,
                }
            )

        technicians = list(state.get("technicians") or [])
        if updated_visit is not None and technicians and not escalate:
            requested_slot = _normalize_requested_slot(
                result.repair_details.preferred_time_slot, customer_msg
            )
            avail_slots, _ = get_slot_availability(
                updated_visit, technicians, list(state.get("visits") or [])
            )
            alt_str = ", ".join(s.value for s in avail_slots)

            if requested_slot is not None and avail_slots and requested_slot not in avail_slots:
                slot_msg = (
                    f"The {requested_slot.value} slot is already booked. "
                    f"Available slots are: {alt_str}. Please choose an alternate slot."
                )
            elif (
                result.repair_details.needs_clarification
                and "preferred_time_slot" in result.repair_details.missing_fields
            ) or _has_vague_time_without_concrete_slot(
                result.repair_details.preferred_time_slot, customer_msg
            ):
                slot_msg = (
                    f"Could you please choose a specific time slot? Available slots are: {alt_str}."
                    if alt_str
                    else "Could you please specify a preferred time slot (e.g., 14:00-16:00)?"
                )
            else:
                slot_msg = ""

            if slot_msg:
                updated_details = result.repair_details.model_copy(
                    update={
                        "preferred_time_slot": None,
                        "needs_clarification": True,
                        "missing_fields": sorted(
                            set(result.repair_details.missing_fields) | {"preferred_time_slot"}
                        ),
                        "clarification_reason": slot_msg,
                    }
                )
                result = result.model_copy(
                    update={
                        "repair_details": updated_details,
                        "response_text": slot_msg,
                        "is_complete": False,
                    }
                )
                if new_turns and new_turns[-1].role == "assistant":
                    new_turns[-1] = ConversationTurn(
                        role="assistant",
                        content=slot_msg,
                        timestamp=new_turns[-1].timestamp,
                    )

        return {
            "message_cursor": cursor + 1,
            "visit": updated_visit,
            "call_session": call_session,
            "repair_state": result.state,
            "detail_result": result,
            "repair_details": result.repair_details,
            "conversation_history": new_turns,
            "workflow_status": "awaiting_human" if escalate else "collecting_details",
            "human_escalation_required": escalate,
            "human_escalation_reason": esc_reason,
            "human_escalation_source": esc_source,
            "persistence_outcomes": p_entries,
            "errors": errors,
            "execution_history": ["detail_node"],
        }

    def knowledge_node(state: RepairGraphState) -> dict[str, Any]:
        messages = state.get("customer_messages", [])
        cursor = state.get("message_cursor", 0)
        if cursor >= len(messages):
            return {"execution_history": ["knowledge_node"]}

        question = messages[cursor]
        try:
            kb_result = knowledge_agent.answer_question(
                question,
                customer_id=state.get("customer_id"),
                visit_id=state.get("visit_id"),
            )
        except Exception as exc:
            reason = f"KnowledgeAgent node error: {exc}"
            return {
                "message_cursor": cursor + 1,
                "workflow_status": "awaiting_human",
                "human_escalation_required": True,
                "human_escalation_reason": reason,
                "human_escalation_source": "knowledge_agent",
                "errors": [reason],
                "execution_history": ["knowledge_node"],
            }

        p_entries, p_errors = _record_persistence(
            knowledge_agent.last_persistence_outcome, "knowledge"
        )
        now = effective_now()
        turns = [
            ConversationTurn(role="customer", content=question, timestamp=now),
            ConversationTurn(role="assistant", content=kb_result.answer, timestamp=now),
        ]

        return {
            "message_cursor": cursor + 1,
            "knowledge_result": kb_result,
            "conversation_history": turns,
            "workflow_status": (
                "awaiting_human" if kb_result.requires_human else "knowledge_answered"
            ),
            "human_escalation_required": kb_result.requires_human,
            "human_escalation_reason": kb_result.escalation_reason,
            "human_escalation_source": (
                "knowledge_agent" if kb_result.requires_human else None
            ),
            "persistence_outcomes": p_entries,
            "errors": p_errors,
            "execution_history": ["knowledge_node"],
        }

    def waiting_list_backfill_node(state: RepairGraphState) -> dict[str, Any]:
        visit = state.get("visit")
        if visit is None:
            reason = "Missing vacant visit for waiting-list backfill."
            return {
                "workflow_status": "backfill_failed",
                "errors": [reason],
                "execution_history": ["waiting_list_backfill_node"],
            }

        bf_result, p_outcomes = backfill_coordinator.run_backfill(
            original_visit=visit,
            waiting_list=list(state.get("waiting_list", [])),
            customers=list(state.get("customers", [])),
            existing_visits=list(state.get("visits", [])),
            technicians=list(state.get("technicians", [])),
            backfill_inputs=dict(state.get("backfill_inputs") or {}),
            prior_attempts=list(state.get("backfill_attempts", [])),
        )

        p_entries: list[dict[str, Any]] = []
        p_errors: list[str] = []
        for idx, outcome in enumerate(p_outcomes):
            entries, errs = _record_persistence(outcome, f"backfill_{idx}")
            p_entries.extend(entries)
            p_errors.extend(errs)

        updated_visits = list(state.get("visits", []))
        updated_customers = list(state.get("customers", []))
        updated_interactions = dict(state.get("interactions") or {})

        if (
            bf_result.status == BackfillOutcomeStatus.REPLACEMENT_SCHEDULED
            and bf_result.replacement_visit is not None
        ):
            rep_v = bf_result.replacement_visit
            if not any(v.visit_id == rep_v.visit_id for v in updated_visits):
                updated_visits.append(rep_v)
            if not any(c.customer_id == rep_v.customer_id for c in updated_customers):
                wl_entry = next(
                    (
                        w
                        for w in state.get("waiting_list", [])
                        if w.customer_id == rep_v.customer_id
                    ),
                    None,
                )
                if wl_entry is not None:
                    updated_customers.append(
                        Customer(
                            customer_id=wl_entry.customer_id,
                            name=wl_entry.name,
                            phone=wl_entry.phone,
                            location=wl_entry.location,
                        )
                    )
            updated_interactions[rep_v.visit_id] = CustomerInteractionInput(
                customer_id=rep_v.customer_id,
                visit_id=rep_v.visit_id,
                appliance_type=rep_v.appliance_type,
                requested_slot=rep_v.preferred_slot,
            )

        escalate = bf_result.status == BackfillOutcomeStatus.HUMAN_ESCALATION
        return {
            "visits": updated_visits,
            "customers": updated_customers,
            "interactions": updated_interactions,
            "backfill_result": bf_result,
            "backfill_attempts": bf_result.attempts,
            "workflow_status": bf_result.status.value,
            "human_escalation_required": escalate,
            "human_escalation_reason": bf_result.reason if escalate else None,
            "human_escalation_source": "waiting_list_backfill" if escalate else None,
            "persistence_outcomes": p_entries,
            "errors": p_errors,
            "execution_history": ["waiting_list_backfill_node"],
        }

    def decision_node(state: RepairGraphState) -> dict[str, Any]:
        customer = state.get("customer")
        visit = state.get("visit")
        daily_customers = list(state.get("customers", []))
        daily_visits = list(state.get("visits", []))

        if not daily_customers and customer is None:
            reason = "Missing customer records for scheduling."
            return {
                "workflow_status": "failed",
                "human_escalation_required": True,
                "human_escalation_reason": reason,
                "human_escalation_source": "decision_node",
                "errors": [reason],
                "execution_history": ["decision_node"],
            }

        # Deduplicate when combining active customer/visit with daily datasets,
        # ensuring the synchronized active visit replaces any stale copy.
        seen_customer_ids = {c.customer_id for c in daily_customers}
        if customer is not None and customer.customer_id not in seen_customer_ids:
            daily_customers.append(customer)

        if visit is not None:
            replaced = False
            for idx, existing_v in enumerate(daily_visits):
                if existing_v.visit_id == visit.visit_id:
                    daily_visits[idx] = visit
                    replaced = True
                    break
            if not replaced:
                daily_visits.append(visit)

        merged_interactions: dict[str, CustomerInteractionInput] = dict(
            state.get("interactions") or {}
        )
        if customer is not None and visit is not None:
            merged_interactions[visit.visit_id] = CustomerInteractionInput(
                customer_id=customer.customer_id,
                visit_id=visit.visit_id,
                call_session=state.get("call_session"),
                detail_result=state.get("detail_result"),
                repair_details=state.get("repair_details"),
                knowledge_result=state.get("knowledge_result"),
            )

        target_date = state.get("appointment_date") or (
            visit.appointment_date
            if visit is not None
            else (daily_visits[0].appointment_date if daily_visits else None)
        )

        try:
            decision = decision_agent.generate_schedule(
                customers=daily_customers,
                visits=daily_visits,
                technicians=state.get("technicians", []),
                waiting_list=state.get("waiting_list", []),
                interactions=merged_interactions,
                appointment_date=target_date,
            )
        except Exception as exc:
            reason = f"DecisionAgent error: {exc}"
            return {
                "workflow_status": "failed",
                "human_escalation_required": True,
                "human_escalation_reason": reason,
                "human_escalation_source": "decision_node",
                "errors": [reason],
                "execution_history": ["decision_node"],
            }

        p_entries, p_errors = _record_persistence(
            decision_agent.last_persistence_outcome, "decision"
        )

        has_escalations = bool(decision.escalations) or not decision.validation_passed
        esc_reason = (
            decision.escalations[0].reason
            if decision.escalations
            else (
                "; ".join(decision.validation_errors)
                if decision.validation_errors
                else None
            )
        )
        esc_source = (
            decision.escalations[0].source
            if decision.escalations
            else ("schedule_validation" if decision.validation_errors else None)
        )

        return {
            "schedule_decision": decision,
            "workflow_status": "awaiting_human" if has_escalations else "completed",
            "human_escalation_required": has_escalations,
            "human_escalation_reason": esc_reason,
            "human_escalation_source": esc_source,
            "persistence_outcomes": p_entries,
            "errors": p_errors,
            "execution_history": ["decision_node"],
        }

    def human_escalation_node(state: RepairGraphState) -> dict[str, Any]:
        reason = state.get("human_escalation_reason") or "Human review required."
        source = state.get("human_escalation_source") or "workflow"
        esc_persistence: list[dict[str, Any]] = []
        esc_errors: list[str] = []

        if effective_mongo is not None:
            try:
                HumanEscalationRepository(effective_mongo).save_escalation(
                    customer_id=state.get("customer_id", "unknown"),
                    visit_id=state.get("visit_id"),
                    source_agent=source,
                    escalation_reason=reason,
                    context={"workflow_id": state.get("workflow_id")},
                    escalation_status="open",
                )
                esc_persistence.append(
                    {
                        "stage": "human_escalation",
                        "postgres_ok": True,
                        "mongo_ok": True,
                        "fully_persisted": True,
                        "errors": [],
                    }
                )
            except Exception as exc:
                err = f"MongoDB human_escalation persistence failed: {exc}"
                esc_errors.append(err)
                esc_persistence.append(
                    {
                        "stage": "human_escalation",
                        "postgres_ok": True,
                        "mongo_ok": False,
                        "fully_persisted": False,
                        "errors": [err],
                    }
                )

        resume_value = interrupt(
            {
                "workflow_id": state.get("workflow_id"),
                "customer_id": state.get("customer_id"),
                "visit_id": state.get("visit_id"),
                "reason": reason,
                "source": source,
                "persistence_errors": list(esc_errors),
            }
        )

        try:
            human_decision = (
                resume_value
                if isinstance(resume_value, HumanDecision)
                else HumanDecision.model_validate(resume_value)
            )
        except (ValidationError, Exception) as exc:
            return {
                "workflow_status": "invalid_human_decision",
                "persistence_outcomes": esc_persistence,
                "errors": [*esc_errors, f"Invalid human decision: {exc}"],
                "execution_history": ["human_escalation_node"],
            }

        if effective_mongo is not None:
            try:
                AgentDecisionLogRepository(effective_mongo).save_decision_log(
                    visit_id=state.get("visit_id"),
                    customer_id=state.get("customer_id", "unknown"),
                    agent_name="human_operator",
                    decision_status=human_decision.action.value,
                    decision_reason=human_decision.notes or reason,
                    payload=human_decision.model_dump(mode="json"),
                )
                esc_persistence.append(
                    {
                        "stage": "human_decision",
                        "postgres_ok": True,
                        "mongo_ok": True,
                        "fully_persisted": True,
                        "errors": [],
                    }
                )
            except Exception as exc:
                err = f"MongoDB human_decision logging failed: {exc}"
                esc_errors.append(err)
                esc_persistence.append(
                    {
                        "stage": "human_decision",
                        "postgres_ok": True,
                        "mongo_ok": False,
                        "fully_persisted": False,
                        "errors": [err],
                    }
                )

        decision = state.get("schedule_decision")
        remaining_unresolved = bool(
            decision is not None
            and (
                decision.escalations
                or any(
                    u.allocation_status
                    in (AllocationStatus.HUMAN_ESCALATION, AllocationStatus.PENDING_DETAILS)
                    for u in decision.unassigned_visits
                )
                or any(
                    w.allocation_status
                    in (AllocationStatus.PENDING_DETAILS, AllocationStatus.HUMAN_ESCALATION)
                    for w in decision.waiting_list_outcomes
                )
            )
        )

        status_map = {
            HumanDecisionAction.APPROVE_SCHEDULE: (
                "human_approved_with_unresolved_cases"
                if remaining_unresolved
                else "human_approved"
            ),
            HumanDecisionAction.REJECT_SCHEDULE: "human_rejected",
            HumanDecisionAction.REQUEST_MORE_INFO: "awaiting_more_info",
            HumanDecisionAction.MANUAL_RESCHEDULE: "manual_rescheduled",
            HumanDecisionAction.NEEDS_FOLLOW_UP: "needs_follow_up",
        }

        still_requires_escalation = (
            remaining_unresolved
            if human_decision.action == HumanDecisionAction.APPROVE_SCHEDULE
            else human_decision.action
            in (
                HumanDecisionAction.NEEDS_FOLLOW_UP,
                HumanDecisionAction.REQUEST_MORE_INFO,
            )
        )

        return {
            "human_decision": human_decision,
            "human_escalation_required": still_requires_escalation,
            "workflow_status": status_map[human_decision.action],
            "persistence_outcomes": esc_persistence,
            "errors": esc_errors,
            "execution_history": ["human_escalation_node"],
        }

    # ------------------------------------------------------------------
    # Conditional Routers
    # ------------------------------------------------------------------
    def _route_next_message(state: RepairGraphState) -> str:
        if state.get("human_escalation_required"):
            return "human_escalation_node"
        messages = state.get("customer_messages", [])
        cursor = state.get("message_cursor", 0)
        if cursor < len(messages):
            if is_customer_question(messages[cursor]):
                return "knowledge_node"
            return "detail_node"
        return "decision_node"

    def route_after_calling(state: RepairGraphState) -> str:
        if state.get("human_escalation_required"):
            return "human_escalation_node"
        session = state.get("call_session")
        if session is None:
            return "human_escalation_node"
        if session.customer_choice in (CustomerChoice.CONFIRM, CustomerChoice.RESCHEDULE):
            return _route_next_message(state)
        has_waiting = bool(state.get("waiting_list"))
        if has_waiting and (
            session.customer_choice == CustomerChoice.CANCEL
            or (
                session.call_status == CallStatus.NO_ANSWER
                and state.get("allow_no_answer_backfill", True)
            )
        ):
            return "waiting_list_backfill_node"
        return "decision_node"

    def route_after_backfill(state: RepairGraphState) -> str:
        if state.get("human_escalation_required"):
            return "human_escalation_node"
        return "decision_node"

    def route_after_decision(state: RepairGraphState) -> str:
        if state.get("human_escalation_required"):
            return "human_escalation_node"
        return END

    # ------------------------------------------------------------------
    # Graph Assembly
    # ------------------------------------------------------------------
    graph = StateGraph(RepairGraphState)
    graph.add_node("calling_node", calling_node)
    graph.add_node("detail_node", detail_node)
    graph.add_node("knowledge_node", knowledge_node)
    graph.add_node("waiting_list_backfill_node", waiting_list_backfill_node)
    graph.add_node("decision_node", decision_node)
    graph.add_node("human_escalation_node", human_escalation_node)

    graph.add_edge(START, "calling_node")
    graph.add_conditional_edges(
        "calling_node",
        route_after_calling,
        {
            "detail_node": "detail_node",
            "knowledge_node": "knowledge_node",
            "waiting_list_backfill_node": "waiting_list_backfill_node",
            "decision_node": "decision_node",
            "human_escalation_node": "human_escalation_node",
        },
    )
    graph.add_conditional_edges(
        "waiting_list_backfill_node",
        route_after_backfill,
        {
            "decision_node": "decision_node",
            "human_escalation_node": "human_escalation_node",
        },
    )
    graph.add_conditional_edges(
        "detail_node",
        _route_next_message,
        {
            "detail_node": "detail_node",
            "knowledge_node": "knowledge_node",
            "decision_node": "decision_node",
            "human_escalation_node": "human_escalation_node",
        },
    )
    graph.add_conditional_edges(
        "knowledge_node",
        _route_next_message,
        {
            "detail_node": "detail_node",
            "knowledge_node": "knowledge_node",
            "decision_node": "decision_node",
            "human_escalation_node": "human_escalation_node",
        },
    )
    graph.add_conditional_edges(
        "decision_node",
        route_after_decision,
        {
            "human_escalation_node": "human_escalation_node",
            END: END,
        },
    )
    graph.add_edge("human_escalation_node", END)

    return graph.compile(checkpointer=checkpointer or MemorySaver())
