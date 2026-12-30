"""Outbound IVR Calling Agent for appointment confirmation (Level 2)."""

from __future__ import annotations

import re
from datetime import datetime, time
from typing import Callable, Optional
from uuid import uuid4
from zoneinfo import ZoneInfo

from app.config import settings
from app.schemas.call import CallEventType, CallLogEntry, CallSession
from app.schemas.customer import Customer, Language
from app.schemas.state import CallStatus, CustomerChoice
from app.schemas.visit import Visit
from app.services.call_logger import CallLogger
from app.services.persistence_service import PersistenceOutcome, PersistenceService
from app.services.telephony_simulator import TelephonyProvider

OPT_OUT_TOKENS = {"opt_out", "opt-out", "stop", "dnd", "unsubscribe"}

OPT_OUT_PHRASES = (
    "do not call me",
    "dont call me",
    "stop calling",
    "do not contact me by phone",
    "dont contact me by phone",
    "remove my number from your calling list",
    "remove my number from the calling list",
    "no more calls",
    "never call me again",
)

WINDOW_FORMAT_PATTERN = re.compile(r"^\d{2}:\d{2}-\d{2}:\d{2}$")

APPOINTMENT_PROMPTS: dict[Language, str] = {
    Language.ENGLISH: (
        "Press 1 to confirm tomorrow's visit, 2 to cancel, or 3 to reschedule."
    ),
    Language.HINDI: (
        "Kal ki visit confirm karne ke liye 1 dabayein, "
        "cancel karne ke liye 2 dabayein, "
        "aur reschedule karne ke liye 3 dabayein."
    ),
}

INVALID_LANGUAGE_PROMPT = (
    "Invalid selection. For Hindi, press 1. For English, press 2."
)

INVALID_APPOINTMENT_PROMPTS: dict[Language, str] = {
    Language.ENGLISH: (
        "Invalid selection. Press 1 to confirm tomorrow's visit, "
        "2 to cancel, or 3 to reschedule."
    ),
    Language.HINDI: (
        "Galat vikalp. Kal ki visit confirm karne ke liye 1 dabayein, "
        "cancel karne ke liye 2 dabayein, aur reschedule karne ke liye 3 dabayein."
    ),
}

OUTCOME_MESSAGES: dict[tuple[Language, CustomerChoice], str] = {
    (Language.ENGLISH, CustomerChoice.CONFIRM): (
        "Thank you. Your repair appointment for tomorrow is confirmed. Goodbye."
    ),
    (Language.ENGLISH, CustomerChoice.CANCEL): (
        "Your repair appointment for tomorrow has been cancelled. Goodbye."
    ),
    (Language.ENGLISH, CustomerChoice.RESCHEDULE): (
        "Your reschedule request has been noted. Our team will follow up shortly. Goodbye."
    ),
    (Language.ENGLISH, CustomerChoice.OPT_OUT): (
        "You have been opted out of further automated voice calls. Goodbye."
    ),
    (Language.HINDI, CustomerChoice.CONFIRM): (
        "Dhanyavaad. Kal ke liye aapki repair visit confirm ho gayi hai. Namaste."
    ),
    (Language.HINDI, CustomerChoice.CANCEL): (
        "Kal ke liye aapki repair visit cancel kar di gayi hai. Namaste."
    ),
    (Language.HINDI, CustomerChoice.RESCHEDULE): (
        "Aapka reschedule anurodh darj kar liya gaya hai. Hamari team jald sampark karegi. Namaste."
    ),
    (Language.HINDI, CustomerChoice.OPT_OUT): (
        "Aapko aage ki automated voice calls se opt-out kar diya gaya hai. Namaste."
    ),
}

MAX_ATTEMPTS_MESSAGES: dict[Optional[Language], str] = {
    Language.ENGLISH: "Maximum invalid attempts reached. Ending call. Goodbye.",
    Language.HINDI: "Adhik baar galat vikalp chuna gaya hai. Call samapt ki ja rahi hai. Namaste.",
    None: "Maximum invalid attempts reached. Ending call. Goodbye.",
}


def _normalize_text(text: str) -> str:
    """Lowercase text, strip punctuation, and collapse whitespace for phrase matching."""
    without_punct = re.sub(r"[^\w\s-]", "", text.lower())
    return re.sub(r"\s+", " ", without_punct).strip()


def _is_opt_out(user_input: Optional[str]) -> bool:
    """Return True if customer input is an explicit token or natural-language opt-out."""
    if user_input is None:
        return False
    raw = user_input.strip().lower()
    if raw in OPT_OUT_TOKENS:
        return True
    normalized = _normalize_text(user_input)
    if normalized in OPT_OUT_TOKENS:
        return True
    return any(phrase in normalized for phrase in OPT_OUT_PHRASES)


def _is_within_call_window(window: Optional[str], current_time: time) -> bool:
    """Check whether current_time falls within an ordinary or overnight HH:MM-HH:MM window."""
    if not window:
        return True

    cleaned = window.strip()
    if not WINDOW_FORMAT_PATTERN.match(cleaned):
        raise ValueError(
            f"Invalid preferred_call_window format: '{window}'. Expected HH:MM-HH:MM."
        )

    start_str, end_str = cleaned.split("-", maxsplit=1)
    try:
        start_time = time.fromisoformat(start_str)
        end_time = time.fromisoformat(end_str)
    except ValueError as exc:
        raise ValueError(
            f"Invalid time values in preferred_call_window '{window}'."
        ) from exc

    if start_time <= end_time:
        return start_time <= current_time <= end_time
    # Overnight window (e.g. 22:00-02:00)
    return current_time >= start_time or current_time <= end_time


class CallingAgent:
    """Modular outbound IVR calling agent for tomorrow's appointment confirmation."""

    def __init__(
        self,
        telephony: TelephonyProvider,
        call_logger: Optional[CallLogger] = None,
        company_name: Optional[str] = None,
        timezone: Optional[str] = None,
        now_fn: Optional[Callable[[], datetime]] = None,
        max_invalid_attempts: int = 3,
        persistence_service: Optional[PersistenceService] = None,
    ) -> None:
        self.telephony = telephony
        self.call_logger = call_logger or CallLogger()
        self.company_name = company_name or settings.repair_service_company_name
        self.timezone = timezone or settings.timezone
        self._now_fn = now_fn or (lambda: datetime.now(ZoneInfo(self.timezone)))
        self.max_invalid_attempts = max_invalid_attempts
        self.persistence_service = persistence_service
        self.last_persistence_outcome: Optional[PersistenceOutcome] = None

    def build_initial_greeting(self) -> str:
        """Build the initial IVR greeting with the configured company name."""
        return (
            f"Hello! This is an automated call from {self.company_name} "
            "regarding your appliance repair appointment scheduled for tomorrow. "
            "For Hindi, press 1. For English, press 2."
        )

    def _record_event(
        self,
        session: CallSession,
        event_type: CallEventType,
        customer_input: Optional[str] = None,
        system_response: Optional[str] = None,
    ) -> None:
        """Append a structured log entry to the session and emit it via CallLogger."""
        entry = CallLogEntry(
            call_id=session.call_id,
            customer_id=session.customer_id,
            visit_id=session.visit_id,
            timestamp=self._now_fn(),
            event_type=event_type,
            customer_input=customer_input,
            system_response=system_response,
            selected_language=session.selected_language,
            call_status=session.call_status,
        )
        session.conversation_history.append(entry)
        self.call_logger.log_event(entry)

    def _finish_session(
        self,
        customer: Customer,
        session: CallSession,
        visit: Optional[Visit] = None,
    ) -> CallSession:
        """Persist session JSON locally and, if configured, to the database."""
        self.call_logger.save_session(session)
        if self.persistence_service is not None:
            self.last_persistence_outcome = self.persistence_service.persist_call_outcome(
                customer, session, visit=visit
            )
        return session

    def _handle_opt_out(
        self,
        session: CallSession,
        customer: Customer,
        raw_input: str,
    ) -> CallSession:
        """Update customer opt-out preference, log the event, and terminate the call."""
        customer.contact_preferences.voice_call_opt_out = True
        session.customer_choice = CustomerChoice.OPT_OUT
        session.call_status = CallStatus.OPTED_OUT
        session.ended_at = self._now_fn()

        lang = session.selected_language or Language.ENGLISH
        closing_msg = OUTCOME_MESSAGES[(lang, CustomerChoice.OPT_OUT)]
        self.telephony.play_message(closing_msg)
        self._record_event(
            session,
            CallEventType.OPT_OUT_REQUESTED,
            customer_input=raw_input,
            system_response=closing_msg,
        )
        return self._finish_session(customer, session)

    def run_call(
        self,
        customer: Customer,
        visit: Visit,
        call_id: Optional[str] = None,
    ) -> CallSession:
        """Execute the outbound IVR workflow for a single customer visit."""
        now = self._now_fn()
        session = CallSession(
            call_id=call_id or f"CALL-{uuid4().hex[:8].upper()}",
            customer_id=customer.customer_id,
            visit_id=visit.visit_id,
            started_at=now,
        )

        # 1. Pre-check: existing voice call opt-out
        if customer.contact_preferences.voice_call_opt_out:
            session.call_status = CallStatus.SKIPPED_OPT_OUT
            session.failure_reason = "Customer has opted out of voice calls."
            session.ended_at = self._now_fn()
            self._record_event(
                session,
                CallEventType.CALL_BLOCKED,
                system_response=session.failure_reason,
            )
            self.call_logger.save_session(session)
            return session

        # 2. Pre-check: preferred calling window
        preferred_window = customer.contact_preferences.preferred_call_window
        if not _is_within_call_window(preferred_window, now.time()):
            session.call_status = CallStatus.SKIPPED_OUTSIDE_WINDOW
            session.failure_reason = (
                f"Current time {now.strftime('%H:%M')} is outside preferred calling "
                f"window {preferred_window}."
            )
            session.ended_at = self._now_fn()
            self._record_event(
                session,
                CallEventType.CALL_BLOCKED,
                system_response=session.failure_reason,
            )
            self.call_logger.save_session(session)
            return session

        # 3. Simulate ringing
        session.call_status = CallStatus.IN_PROGRESS
        self._record_event(
            session,
            CallEventType.CALL_RINGING,
            system_response=f"Dialing {customer.phone}",
        )
        if not self.telephony.ring(customer.phone):
            session.call_status = CallStatus.NO_ANSWER
            session.failure_reason = "Customer did not answer the call."
            session.ended_at = self._now_fn()
            self._record_event(
                session,
                CallEventType.CALL_NO_ANSWER,
                system_response=session.failure_reason,
            )
            self.call_logger.save_session(session)
            return session

        # 4. Greeting & Language selection (up to max_invalid_attempts consecutive)
        consecutive_invalid = 0
        prompt = self.build_initial_greeting()
        first_prompt = True

        while session.selected_language is None:
            if first_prompt:
                self._record_event(
                    session,
                    CallEventType.GREETING_PLAYED,
                    system_response=prompt,
                )
                first_prompt = False

            raw_input = self.telephony.prompt_input(prompt)

            if _is_opt_out(raw_input):
                return self._handle_opt_out(session, customer, raw_input or "opt_out")

            cleaned = (raw_input or "").strip()
            if cleaned == "1":
                session.selected_language = Language.HINDI
                self._record_event(
                    session,
                    CallEventType.LANGUAGE_SELECTED,
                    customer_input=cleaned,
                    system_response="Hindi selected.",
                )
            elif cleaned == "2":
                session.selected_language = Language.ENGLISH
                self._record_event(
                    session,
                    CallEventType.LANGUAGE_SELECTED,
                    customer_input=cleaned,
                    system_response="English selected.",
                )
            else:
                session.invalid_attempts += 1
                consecutive_invalid += 1
                self._record_event(
                    session,
                    CallEventType.INVALID_LANGUAGE_KEY,
                    customer_input=raw_input,
                    system_response=INVALID_LANGUAGE_PROMPT,
                )
                if consecutive_invalid >= self.max_invalid_attempts:
                    session.call_status = CallStatus.FAILED
                    session.failure_reason = (
                        "Maximum consecutive invalid attempts reached during language selection."
                    )
                    session.ended_at = self._now_fn()
                    closing = MAX_ATTEMPTS_MESSAGES[None]
                    self.telephony.play_message(closing)
                    self._record_event(
                        session,
                        CallEventType.MAX_INVALID_ATTEMPTS,
                        system_response=closing,
                    )
                    self.call_logger.save_session(session)
                    return session
                prompt = INVALID_LANGUAGE_PROMPT

        # 5. Appointment confirmation selection
        selected_lang = session.selected_language
        consecutive_invalid = 0
        appt_prompt = APPOINTMENT_PROMPTS[selected_lang]

        while session.customer_choice is None:
            self._record_event(
                session,
                CallEventType.APPOINTMENT_PROMPTED,
                system_response=appt_prompt,
            )
            raw_input = self.telephony.prompt_input(appt_prompt)

            if _is_opt_out(raw_input):
                return self._handle_opt_out(session, customer, raw_input or "opt_out")

            cleaned = (raw_input or "").strip()
            choice_map: dict[str, tuple[CustomerChoice, CallEventType]] = {
                "1": (CustomerChoice.CONFIRM, CallEventType.APPOINTMENT_CONFIRMED),
                "2": (CustomerChoice.CANCEL, CallEventType.APPOINTMENT_CANCELLED),
                "3": (CustomerChoice.RESCHEDULE, CallEventType.RESCHEDULE_REQUESTED),
            }

            if cleaned in choice_map:
                choice, event_type = choice_map[cleaned]
                session.customer_choice = choice
                session.call_status = CallStatus.COMPLETED
                session.ended_at = self._now_fn()
                closing_msg = OUTCOME_MESSAGES[(selected_lang, choice)]
                self.telephony.play_message(closing_msg)
                self._record_event(
                    session,
                    event_type,
                    customer_input=cleaned,
                    system_response=closing_msg,
                )
            else:
                session.invalid_attempts += 1
                consecutive_invalid += 1
                retry_msg = INVALID_APPOINTMENT_PROMPTS[selected_lang]
                self._record_event(
                    session,
                    CallEventType.INVALID_APPOINTMENT_KEY,
                    customer_input=raw_input,
                    system_response=retry_msg,
                )
                if consecutive_invalid >= self.max_invalid_attempts:
                    session.call_status = CallStatus.FAILED
                    session.failure_reason = (
                        "Maximum consecutive invalid attempts reached during appointment selection."
                    )
                    session.ended_at = self._now_fn()
                    closing = MAX_ATTEMPTS_MESSAGES[selected_lang]
                    self.telephony.play_message(closing)
                    self._record_event(
                        session,
                        CallEventType.MAX_INVALID_ATTEMPTS,
                        system_response=closing,
                    )
                    self.call_logger.save_session(session)
                    return session
                appt_prompt = retry_msg

        return self._finish_session(customer, session)
