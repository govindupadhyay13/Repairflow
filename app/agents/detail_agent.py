"""Level 3 Detail Agent for conversational repair-detail extraction."""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Callable, Optional
from zoneinfo import ZoneInfo

from pydantic import ValidationError

from app.config import settings
from app.schemas.call import CallSession
from app.schemas.customer import Customer, Language
from app.schemas.details import (
    REQUIRED_DETAIL_FIELDS,
    DetailAgentResult,
    RepairDetails,
)
from app.schemas.state import (
    ConversationTurn,
    CustomerChoice,
    FinalDecision,
    RepairState,
)
from app.services.llm_client import DetailExtractor, LangChainDetailExtractor
from app.services.persistence_service import PersistenceOutcome, PersistenceService

logger = logging.getLogger("repairflow.detail_agent")

FIELD_LABELS: dict[Language, dict[str, str]] = {
    Language.ENGLISH: {
        "appliance_problem": "the appliance and the issue you are facing",
        "address_landmark": "a nearby landmark for your address",
        "preferred_time_slot": "your specific preferred time slot",
    },
    Language.HINDI: {
        "appliance_problem": "appliance aur usmein kya kharabi hai",
        "address_landmark": "aapke ghar ke paas koi landmark",
        "preferred_time_slot": "aapka pasandida time slot",
    },
}


def _join_labels(labels: list[str], language: Language) -> str:
    """Join human-readable field prompts naturally for Hindi or English."""
    if not labels:
        return ""
    if len(labels) == 1:
        return labels[0]
    conjunction = " aur " if language == Language.HINDI else " and "
    return ", ".join(labels[:-1]) + conjunction + labels[-1]


def _merge_details(
    previous: RepairDetails, extracted: RepairDetails
) -> RepairDetails:
    """Merge newly extracted details with prior turn details without fabricating."""
    merged_data: dict[str, object] = {}
    for field_name in REQUIRED_DETAIL_FIELDS:
        new_val = getattr(extracted, field_name)
        old_val = getattr(previous, field_name)
        # If the model explicitly flagged this field as ambiguous/missing, clear it
        if new_val is None and field_name in extracted.missing_fields and extracted.clarification_reason:
            merged_data[field_name] = None
        else:
            merged_data[field_name] = new_val if new_val is not None else old_val

    still_missing = [
        f for f in REQUIRED_DETAIL_FIELDS if merged_data[f] is None
    ]
    needs_clarification = (
        bool(still_missing)
        or bool(extracted.clarification_reason)
        or extracted.intent_revision is not None
    )

    return RepairDetails(
        appliance_problem=merged_data["appliance_problem"],  # type: ignore[arg-type]
        address_landmark=merged_data["address_landmark"],  # type: ignore[arg-type]
        preferred_time_slot=merged_data["preferred_time_slot"],  # type: ignore[arg-type]
        needs_clarification=needs_clarification,
        missing_fields=still_missing,
        clarification_reason=extracted.clarification_reason,
        intent_revision=extracted.intent_revision,
        revision_reason=extracted.revision_reason,
    )


class DetailAgent:
    """Conversational agent that extracts structured repair details via LangChain."""

    def __init__(
        self,
        extractor: Optional[DetailExtractor] = None,
        timezone: Optional[str] = None,
        now_fn: Optional[Callable[[], datetime]] = None,
        persistence_service: Optional[PersistenceService] = None,
    ) -> None:
        self._extractor = extractor
        self.timezone = timezone or settings.timezone
        self._now_fn = now_fn or (lambda: datetime.now(ZoneInfo(self.timezone)))
        self.persistence_service = persistence_service
        self.last_persistence_outcome: Optional[PersistenceOutcome] = None

    def _get_extractor(self) -> DetailExtractor:
        """Return injected extractor or lazily create the LangChain Gemini extractor."""
        if self._extractor is None:
            self._extractor = LangChainDetailExtractor()
        return self._extractor

    def create_initial_state(
        self, customer: Customer, call_session: CallSession
    ) -> RepairState:
        """Create a RepairState initialized from Calling Agent context."""
        return RepairState(
            customer_id=customer.customer_id,
            visit_id=call_session.visit_id,
            call_status=call_session.call_status,
            customer_choice=call_session.customer_choice,
            customer_language=call_session.selected_language or Language.ENGLISH,
        )

    def build_initial_prompt(
        self,
        language: Language,
        customer_choice: Optional[CustomerChoice] = None,
    ) -> str:
        """Return the opening Detail Agent prompt in the customer's IVR language."""
        if language == Language.HINDI:
            if customer_choice == CustomerChoice.RESCHEDULE:
                return (
                    "Kripya batayein ki kaunse appliance mein kya samasya hai, "
                    "aapke ghar ke paas kaunsa landmark hai, aur aap kis naye time slot par "
                    "technician chahte hain?"
                )
            return (
                "Kripya batayein ki kaunse appliance mein kya samasya hai, "
                "aapke ghar ke paas kaunsa landmark hai, aur aapka pasandida time slot kya hai?"
            )

        if customer_choice == CustomerChoice.RESCHEDULE:
            return (
                "Please tell me which appliance has an issue and what the problem is, "
                "a nearby landmark for your address, and your new preferred time slot."
            )
        return (
            "Please share what appliance issue you are facing, a nearby landmark for "
            "your address, and your preferred time slot."
        )

    def _build_follow_up_question(
        self,
        language: Language,
        details: RepairDetails,
        intent_revised: bool,
    ) -> str:
        """Build a conversational follow-up question in Hindi or English."""
        labels_map = FIELD_LABELS.get(language, FIELD_LABELS[Language.ENGLISH])
        missing_labels = [
            labels_map[f] for f in details.missing_fields if f in labels_map
        ]

        if intent_revised and details.intent_revision == CustomerChoice.RESCHEDULE:
            if language == Language.HINDI:
                if missing_labels:
                    joined = _join_labels(missing_labels, language)
                    return (
                        "Samajh gaya, hum aapki visit reschedule kar denge. "
                        f"Kripya {joined} bhi bata dein."
                    )
                return (
                    "Samajh gaya, hum aapki visit reschedule kar denge. "
                    "Kripya apna naya pasandida din aur time slot batayein."
                )
            if missing_labels:
                joined = _join_labels(missing_labels, language)
                return (
                    "Got it, we will reschedule your visit instead. "
                    f"Could you also share {joined}?"
                )
            return (
                "Got it, we will reschedule your visit instead. "
                "What new day or time slot would work best for you?"
            )

        if details.clarification_reason and "preferred_time_slot" in details.missing_fields:
            if language == Language.HINDI:
                return (
                    "Kripya ek clear time slot batayein (jaise 09:00-11:00 ya "
                    "14:00-16:00), taaki hum sahi samay note kar sakein."
                )
            return (
                "Could you please specify a clearer time slot (for example, "
                "morning 9-11 AM or afternoon 2-4 PM)?"
            )

        if missing_labels:
            joined = _join_labels(missing_labels, language)
            if language == Language.HINDI:
                return f"Dhanyavaad. Kripya {joined} bhi bata dein."
            return f"Thank you. Could you also share {joined}?"

        if language == Language.HINDI:
            return "Kripya apni jankari thodi aur spasht karein."
        return "Could you please clarify those details?"

    def _build_completion_message(self, language: Language) -> str:
        """Return a closing acknowledgement once all required details are collected."""
        if language == Language.HINDI:
            return "Dhanyavaad, aapki saari jankari note kar li gayi hai."
        return "Thank you, I have noted all your repair details."

    def _build_error_fallback(self, language: Language) -> str:
        """Return a polite fallback prompt when LLM extraction fails."""
        if language == Language.HINDI:
            return (
                "Maaf kijiye, main aapki baat poori tarah samajh nahi paaya. "
                "Kripya appliance ki samasya, landmark aur pasandida time slot dobara batayein."
            )
        return (
            "I had trouble processing that response. Could you please restate "
            "the appliance issue, a nearby landmark, and your preferred time slot?"
        )

    def process_turn(
        self,
        state: RepairState,
        customer_message: str,
        current_details: Optional[RepairDetails] = None,
        call_session: Optional[CallSession] = None,
    ) -> DetailAgentResult:
        """Process one customer message turn and return updated state and details."""
        previous_details = current_details or RepairDetails(
            appliance_problem=state.extracted_appliance_problem,
            address_landmark=state.address_landmark,
        )

        state.conversation_history.append(
            ConversationTurn(
                role="customer",
                content=customer_message,
                timestamp=self._now_fn(),
            )
        )

        try:
            extracted = self._get_extractor().extract(
                customer_message=customer_message,
                language=state.customer_language,
                current_choice=state.customer_choice,
                previous_details=previous_details,
                conversation_history=state.conversation_history,
            )
            if not isinstance(extracted, RepairDetails):
                extracted = RepairDetails.model_validate(extracted)
        except (ValidationError, Exception) as exc:
            logger.warning("Detail extraction failed: %s", exc)
            fallback = self._build_error_fallback(state.customer_language)
            state.conversation_history.append(
                ConversationTurn(
                    role="assistant",
                    content=fallback,
                    timestamp=self._now_fn(),
                )
            )
            fallback_details = previous_details.model_copy(
                update={
                    "needs_clarification": True,
                    "clarification_reason": "Unable to extract structured details from response.",
                }
            )
            return DetailAgentResult(
                state=state,
                repair_details=fallback_details,
                follow_up_question=fallback,
                is_complete=False,
                error=str(exc),
            )

        merged = _merge_details(previous_details, extracted)
        intent_revised = False

        if (
            merged.intent_revision is not None
            and merged.intent_revision != state.customer_choice
        ):
            intent_revised = True
            state.customer_choice = merged.intent_revision
            state.final_decision = FinalDecision.PENDING
            state.decision_reason = (
                merged.revision_reason or "Customer revised their earlier response."
            )
            if call_session is not None:
                call_session.customer_choice = merged.intent_revision

        state.extracted_appliance_problem = merged.appliance_problem
        state.address_landmark = merged.address_landmark
        state.extracted_details = state.extracted_details.model_copy(
            update={
                "problem_description": merged.appliance_problem,
                "address_landmark": merged.address_landmark,
            }
        )

        is_complete = (
            not merged.needs_clarification
            and not merged.missing_fields
            and not intent_revised
        )

        if is_complete:
            reply = self._build_completion_message(state.customer_language)
            follow_up: Optional[str] = None
        else:
            follow_up = self._build_follow_up_question(
                state.customer_language, merged, intent_revised
            )
            reply = follow_up

        state.conversation_history.append(
            ConversationTurn(
                role="assistant",
                content=reply,
                timestamp=self._now_fn(),
            )
        )

        result = DetailAgentResult(
            state=state,
            repair_details=merged,
            follow_up_question=follow_up,
            is_complete=is_complete,
            intent_revised=intent_revised,
        )
        if self.persistence_service is not None:
            self.last_persistence_outcome = (
                self.persistence_service.persist_detail_extraction(
                    result,
                    call_id=call_session.call_id if call_session else None,
                )
            )
        return result
