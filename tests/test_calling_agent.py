"""Automated tests for Level 2 CallingAgent IVR workflows and logging."""

from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from app.agents import CallingAgent
from app.agents.calling_agent import _is_opt_out
from app.schemas import (
    ApplianceType,
    BookingStatus,
    CallEventType,
    CallStatus,
    ConfirmationStatus,
    ContactPreferences,
    Customer,
    CustomerChoice,
    Language,
    Location,
    TimeSlot,
    Visit,
)
from app.services import CallLogger, SimulatedTelephonyProvider

IST = ZoneInfo("Asia/Kolkata")


def _make_customer(
    *,
    preferred_call_window: str | None = "09:00-11:00",
    voice_call_opt_out: bool = False,
) -> Customer:
    return Customer(
        customer_id="CUST-001",
        name="Aarav Sharma",
        phone="+919811234501",
        location=Location(
            address="100 Feet Road, Indiranagar, Bengaluru",
            latitude=12.9784,
            longitude=77.6408,
        ),
        contact_preferences=ContactPreferences(
            preferred_call_window=preferred_call_window,
            voice_call_opt_out=voice_call_opt_out,
        ),
    )


def _make_visit() -> Visit:
    return Visit(
        visit_id="VIS-001",
        customer_id="CUST-001",
        appointment_date=date(2026, 12, 31),
        preferred_slot=TimeSlot.MORNING_EARLY,
        technician_id="TECH-001",
        appliance_type=ApplianceType.AIR_CONDITIONER,
        booking_status=BookingStatus.SCHEDULED,
        confirmation_status=ConfirmationStatus.PENDING,
    )


def _in_window_now() -> datetime:
    return datetime(2026, 12, 30, 10, 0, tzinfo=IST)


def _outside_window_now() -> datetime:
    return datetime(2026, 12, 30, 15, 30, tzinfo=IST)


class _SpyTelephony(SimulatedTelephonyProvider):
    """Test helper that tracks whether ring() was invoked."""

    def __init__(self, answered: bool = True, scripted_inputs: list[str] | None = None):
        super().__init__(
            answered=answered,
            scripted_inputs=scripted_inputs,
            output_fn=lambda _: None,
        )
        self.ring_called = False

    def ring(self, phone: str) -> bool:
        self.ring_called = True
        return super().ring(phone)


def _build_agent(
    tmp_path: Path,
    *,
    answered: bool = True,
    inputs: list[str] | None = None,
    now_fn=_in_window_now,
) -> tuple[CallingAgent, _SpyTelephony]:
    telephony = _SpyTelephony(answered=answered, scripted_inputs=inputs or [])
    logger = CallLogger(log_dir=tmp_path)
    agent = CallingAgent(
        telephony=telephony,
        call_logger=logger,
        company_name="Apex Appliance Care",
        now_fn=now_fn,
    )
    return agent, telephony


def test_successful_hindi_confirmation(tmp_path: Path) -> None:
    """1. Successful Hindi confirmation sets language on session only and confirms."""
    customer = _make_customer()
    visit = _make_visit()
    agent, _ = _build_agent(tmp_path, inputs=["1", "1"])

    session = agent.run_call(customer, visit, call_id="CALL-HI-CONFIRM")

    assert session.selected_language == Language.HINDI
    assert session.customer_choice == CustomerChoice.CONFIRM
    assert session.call_status == CallStatus.COMPLETED
    assert session.invalid_attempts == 0
    assert "language" not in Customer.model_fields
    assert customer.contact_preferences.voice_call_opt_out is False


def test_successful_english_confirmation(tmp_path: Path) -> None:
    """2. Successful English confirmation uses configured company greeting."""
    customer = _make_customer()
    visit = _make_visit()
    agent, _ = _build_agent(tmp_path, inputs=["2", "1"])

    session = agent.run_call(customer, visit, call_id="CALL-EN-CONFIRM")

    assert session.selected_language == Language.ENGLISH
    assert session.customer_choice == CustomerChoice.CONFIRM
    assert session.call_status == CallStatus.COMPLETED
    greeting_events = [
        e for e in session.conversation_history if e.event_type == CallEventType.GREETING_PLAYED
    ]
    assert len(greeting_events) == 1
    assert "Apex Appliance Care" in (greeting_events[0].system_response or "")


def test_customer_cancellation_does_not_opt_out(tmp_path: Path) -> None:
    """3. Appointment cancellation records CANCEL and leaves voice_call_opt_out False."""
    customer = _make_customer()
    visit = _make_visit()
    agent, _ = _build_agent(tmp_path, inputs=["2", "2"])

    session = agent.run_call(customer, visit, call_id="CALL-CANCEL")

    assert session.customer_choice == CustomerChoice.CANCEL
    assert session.call_status == CallStatus.COMPLETED
    assert customer.contact_preferences.voice_call_opt_out is False


def test_reschedule_request(tmp_path: Path) -> None:
    """4. Reschedule request records RESCHEDULE choice and RESCHEDULE_REQUESTED event."""
    customer = _make_customer()
    visit = _make_visit()
    agent, _ = _build_agent(tmp_path, inputs=["1", "3"])

    session = agent.run_call(customer, visit, call_id="CALL-RESCHED")

    assert session.selected_language == Language.HINDI
    assert session.customer_choice == CustomerChoice.RESCHEDULE
    assert session.call_status == CallStatus.COMPLETED
    assert any(
        e.event_type == CallEventType.RESCHEDULE_REQUESTED
        for e in session.conversation_history
    )


def test_customer_does_not_answer_is_persisted(tmp_path: Path) -> None:
    """5. Unanswered calls record NO_ANSWER and persist session JSON."""
    customer = _make_customer()
    visit = _make_visit()
    agent, _ = _build_agent(tmp_path, answered=False)

    session = agent.run_call(customer, visit, call_id="CALL-NO-ANS")

    assert session.call_status == CallStatus.NO_ANSWER
    assert session.selected_language is None
    assert session.customer_choice is None
    saved_file = tmp_path / "CALL-NO-ANS.json"
    assert saved_file.exists()


def test_invalid_language_key_repeats_and_recovers(tmp_path: Path) -> None:
    """6. Invalid language key is logged, repeats prompt, and does not confirm visit."""
    customer = _make_customer()
    visit = _make_visit()
    agent, _ = _build_agent(tmp_path, inputs=["9", "2", "1"])

    session = agent.run_call(customer, visit, call_id="CALL-BAD-LANG")

    assert session.invalid_attempts == 1
    assert session.selected_language == Language.ENGLISH
    assert session.customer_choice == CustomerChoice.CONFIRM
    assert session.call_status == CallStatus.COMPLETED
    invalid_events = [
        e
        for e in session.conversation_history
        if e.event_type == CallEventType.INVALID_LANGUAGE_KEY
    ]
    assert len(invalid_events) == 1
    assert invalid_events[0].customer_input == "9"


def test_invalid_appointment_key_repeats_and_recovers(tmp_path: Path) -> None:
    """7. Invalid appointment key is logged and repeats appointment prompt."""
    customer = _make_customer()
    visit = _make_visit()
    agent, _ = _build_agent(tmp_path, inputs=["2", "5", "1"])

    session = agent.run_call(customer, visit, call_id="CALL-BAD-APPT")

    assert session.invalid_attempts == 1
    assert session.customer_choice == CustomerChoice.CONFIRM
    assert session.call_status == CallStatus.COMPLETED
    invalid_events = [
        e
        for e in session.conversation_history
        if e.event_type == CallEventType.INVALID_APPOINTMENT_KEY
    ]
    assert len(invalid_events) == 1
    assert invalid_events[0].customer_input == "5"


def test_three_consecutive_invalid_attempts_terminates_call(tmp_path: Path) -> None:
    """8. Three consecutive invalid attempts fail and terminate the call."""
    customer = _make_customer()
    visit = _make_visit()
    agent, _ = _build_agent(tmp_path, inputs=["9", "8", "7"])

    session = agent.run_call(customer, visit, call_id="CALL-MAX-INVALID")

    assert session.invalid_attempts == 3
    assert session.call_status == CallStatus.FAILED
    assert session.selected_language is None
    assert session.customer_choice is None
    assert any(
        e.event_type == CallEventType.MAX_INVALID_ATTEMPTS
        for e in session.conversation_history
    )


def test_customer_opts_out_updates_preferences_and_terminates(tmp_path: Path) -> None:
    """9. Explicit opt-out sets voice_call_opt_out=True and is not ordinary cancel."""
    customer = _make_customer()
    visit = _make_visit()
    agent, _ = _build_agent(tmp_path, inputs=["2", "opt_out"])

    session = agent.run_call(customer, visit, call_id="CALL-OPT-OUT")

    assert customer.contact_preferences.voice_call_opt_out is True
    assert session.customer_choice == CustomerChoice.OPT_OUT
    assert session.call_status == CallStatus.OPTED_OUT
    assert any(
        e.event_type == CallEventType.OPT_OUT_REQUESTED
        for e in session.conversation_history
    )


def test_existing_opt_out_customer_is_not_called(tmp_path: Path) -> None:
    """10. Customers with voice_call_opt_out=True are skipped without ringing."""
    customer = _make_customer(voice_call_opt_out=True)
    visit = _make_visit()
    agent, telephony = _build_agent(tmp_path, inputs=["2", "1"])

    session = agent.run_call(customer, visit, call_id="CALL-SKIP-OPT-OUT")

    assert telephony.ring_called is False
    assert session.call_status == CallStatus.SKIPPED_OPT_OUT
    assert session.failure_reason is not None


def test_calling_outside_preferred_window_is_blocked(tmp_path: Path) -> None:
    """11. Calls outside preferred_call_window are skipped without ringing."""
    customer = _make_customer(preferred_call_window="09:00-11:00")
    visit = _make_visit()
    agent, telephony = _build_agent(
        tmp_path, inputs=["2", "1"], now_fn=_outside_window_now
    )

    session = agent.run_call(customer, visit, call_id="CALL-OUTSIDE-WIN")

    assert telephony.ring_called is False
    assert session.call_status == CallStatus.SKIPPED_OUTSIDE_WINDOW
    assert "09:00-11:00" in (session.failure_reason or "")


def test_successful_call_persists_complete_conversation_history(tmp_path: Path) -> None:
    """12. Complete structured conversation history is persisted in JSON."""
    customer = _make_customer()
    visit = _make_visit()
    agent, _ = _build_agent(tmp_path, inputs=["1", "1"])

    session = agent.run_call(customer, visit, call_id="CALL-HISTORY")

    saved_file = tmp_path / "CALL-HISTORY.json"
    assert saved_file.exists()

    payload = json.loads(saved_file.read_text(encoding="utf-8"))
    assert payload["call_id"] == "CALL-HISTORY"
    assert payload["customer_id"] == "CUST-001"
    assert payload["visit_id"] == "VIS-001"
    assert payload["selected_language"] == "Hindi"
    assert payload["call_status"] == "completed"

    events = [entry["event_type"] for entry in payload["conversation_history"]]
    assert events == [
        "call_ringing",
        "greeting_played",
        "language_selected",
        "appointment_prompted",
        "appointment_confirmed",
    ]

    timestamps = [
        datetime.fromisoformat(entry["timestamp"])
        for entry in payload["conversation_history"]
    ]
    assert timestamps == sorted(timestamps)


@pytest.mark.parametrize(
    "phrase",
    [
        "Do not call me again.",
        "Please stop calling.",
        "Don't contact me by phone.",
        "Remove my number from your calling list.",
        "Stop calling me.",
    ],
)
def test_natural_language_opt_out_phrases_detected(phrase: str) -> None:
    """Explicit natural-language opt-out phrases are detected deterministically."""
    assert _is_opt_out(phrase) is True


def test_unrelated_call_mention_is_not_opt_out() -> None:
    """Unrelated mentions of 'call' must not trigger false-positive opt-out."""
    assert _is_opt_out("Will the technician call me before arriving?") is False
    assert _is_opt_out("I missed your call earlier.") is False


def test_opt_out_during_language_selection(tmp_path: Path) -> None:
    """Natural-language opt-out during language selection persists voice_call_opt_out."""
    customer = _make_customer()
    visit = _make_visit()
    agent, _ = _build_agent(tmp_path, inputs=["Do not call me again."])

    session = agent.run_call(customer, visit, call_id="CALL-OPT-LANG")

    assert customer.contact_preferences.voice_call_opt_out is True
    assert session.call_status == CallStatus.OPTED_OUT
    assert session.customer_choice == CustomerChoice.OPT_OUT
    assert session.selected_language is None


def test_opt_out_during_appointment_selection(tmp_path: Path) -> None:
    """Natural-language opt-out during appointment selection persists opt-out."""
    customer = _make_customer()
    visit = _make_visit()
    agent, _ = _build_agent(tmp_path, inputs=["2", "Please stop calling."])

    session = agent.run_call(customer, visit, call_id="CALL-OPT-APPT")

    assert customer.contact_preferences.voice_call_opt_out is True
    assert session.call_status == CallStatus.OPTED_OUT
    assert session.customer_choice == CustomerChoice.OPT_OUT
    assert session.selected_language == Language.ENGLISH


def test_overnight_calling_window_allows_and_blocks_correctly(tmp_path: Path) -> None:
    """Overnight window 22:00-02:00 allows 23:30 and 01:15, and blocks 03:00."""
    customer = _make_customer(preferred_call_window="22:00-02:00")
    visit = _make_visit()

    agent_late, tel_late = _build_agent(
        tmp_path,
        inputs=["2", "1"],
        now_fn=lambda: datetime(2026, 12, 30, 23, 30, tzinfo=IST),
    )
    s_late = agent_late.run_call(customer, visit, call_id="CALL-OVERNIGHT-2330")
    assert tel_late.ring_called is True
    assert s_late.call_status == CallStatus.COMPLETED

    agent_early, tel_early = _build_agent(
        tmp_path,
        inputs=["2", "1"],
        now_fn=lambda: datetime(2026, 12, 31, 1, 15, tzinfo=IST),
    )
    s_early = agent_early.run_call(customer, visit, call_id="CALL-OVERNIGHT-0115")
    assert tel_early.ring_called is True
    assert s_early.call_status == CallStatus.COMPLETED

    agent_out, tel_out = _build_agent(
        tmp_path,
        inputs=["2", "1"],
        now_fn=lambda: datetime(2026, 12, 31, 3, 0, tzinfo=IST),
    )
    s_out = agent_out.run_call(customer, visit, call_id="CALL-OVERNIGHT-0300")
    assert tel_out.ring_called is False
    assert s_out.call_status == CallStatus.SKIPPED_OUTSIDE_WINDOW


def test_chronological_system_before_customer_event_ordering(tmp_path: Path) -> None:
    """System prompt events are logged before customer response events."""
    customer = _make_customer()
    visit = _make_visit()
    tick = [0]

    def advancing_now() -> datetime:
        tick[0] += 1
        return datetime(2026, 12, 30, 10, 0, tick[0], tzinfo=IST)

    agent, _ = _build_agent(
        tmp_path, inputs=["2", "1"], now_fn=advancing_now
    )
    session = agent.run_call(customer, visit, call_id="CALL-CHRONO")

    events = session.conversation_history
    assert [e.event_type for e in events] == [
        CallEventType.CALL_RINGING,
        CallEventType.GREETING_PLAYED,
        CallEventType.LANGUAGE_SELECTED,
        CallEventType.APPOINTMENT_PROMPTED,
        CallEventType.APPOINTMENT_CONFIRMED,
    ]
    assert events[1].timestamp < events[2].timestamp
    assert events[3].timestamp < events[4].timestamp
