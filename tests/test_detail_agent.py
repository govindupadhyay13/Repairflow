"""Automated tests for Level 3 DetailAgent with mocked LangChain/LLM responses."""

from __future__ import annotations

from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

from langchain_core.runnables import RunnableLambda

from app.agents import DetailAgent
from app.schemas import (
    CallSession,
    CallStatus,
    ContactPreferences,
    Customer,
    CustomerChoice,
    Language,
    Location,
    RepairDetails,
    RepairState,
)
from app.services import LangChainDetailExtractor

IST = ZoneInfo("Asia/Kolkata")


def _make_customer() -> Customer:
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
            preferred_call_window="09:00-11:00",
            voice_call_opt_out=False,
        ),
    )


def _make_session(
    language: Language = Language.ENGLISH,
    choice: CustomerChoice = CustomerChoice.CONFIRM,
) -> CallSession:
    return CallSession(
        call_id="CALL-DETAIL-01",
        customer_id="CUST-001",
        visit_id="VIS-001",
        selected_language=language,
        call_status=CallStatus.COMPLETED,
        customer_choice=choice,
    )


class _ScriptedExtractor:
    """Deterministic mock extractor returning queued RepairDetails or exceptions."""

    def __init__(self, responses: list[Any]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def extract(
        self,
        customer_message: str,
        language: Language,
        current_choice: CustomerChoice | None,
        previous_details: RepairDetails,
        conversation_history: list[Any],
    ) -> RepairDetails:
        self.calls.append(
            {
                "customer_message": customer_message,
                "language": language,
                "current_choice": current_choice,
                "previous_details": previous_details,
            }
        )
        next_item = self._responses.pop(0)
        if isinstance(next_item, Exception):
            raise next_item
        return next_item


def _fixed_now() -> datetime:
    return datetime(2026, 12, 30, 10, 15, tzinfo=IST)


def test_complete_english_response() -> None:
    """1. Complete English response extracts all three details cleanly."""
    customer = _make_customer()
    session = _make_session(language=Language.ENGLISH)
    expected = RepairDetails(
        appliance_problem="Washing machine making a loud noise",
        address_landmark="Near Hanuman temple",
        preferred_time_slot="Afternoon",
    )
    agent = DetailAgent(extractor=_ScriptedExtractor([expected]), now_fn=_fixed_now)
    state = agent.create_initial_state(customer, session)

    result = agent.process_turn(
        state,
        "My washing machine is making a loud noise. My house is near Hanuman temple. Afternoon would be better.",
    )

    assert result.is_complete is True
    assert result.follow_up_question is None
    assert result.repair_details.appliance_problem == "Washing machine making a loud noise"
    assert result.repair_details.address_landmark == "Near Hanuman temple"
    assert result.repair_details.preferred_time_slot == "Afternoon"
    assert result.repair_details.missing_fields == []
    assert result.state.extracted_appliance_problem == "Washing machine making a loud noise"
    assert result.state.address_landmark == "Near Hanuman temple"


def test_complete_hindi_response_preserves_language() -> None:
    """2. Complete Hindi response preserves Hindi language from CallSession."""
    customer = _make_customer()
    session = _make_session(language=Language.HINDI)
    expected = RepairDetails(
        appliance_problem="Fridge thanda nahi kar raha hai",
        address_landmark="Shanti Nagar park ke paas",
        preferred_time_slot="11:00-13:00",
    )
    agent = DetailAgent(extractor=_ScriptedExtractor([expected]), now_fn=_fixed_now)
    state = agent.create_initial_state(customer, session)

    result = agent.process_turn(
        state,
        "Mera fridge thanda nahi kar raha hai, ghar Shanti Nagar park ke paas hai, 11 se 1 baje aayein.",
    )

    assert result.is_complete is True
    assert result.state.customer_language == Language.HINDI
    assert "Dhanyavaad" in result.state.conversation_history[-1].content


def test_hinglish_response() -> None:
    """3. Hinglish free-text response is extracted into structured JSON."""
    customer = _make_customer()
    session = _make_session(language=Language.ENGLISH)
    expected = RepairDetails(
        appliance_problem="AC se paani tapak raha hai",
        address_landmark="Opposite Metro Pillar 42",
        preferred_time_slot="16:00-18:00",
    )
    agent = DetailAgent(extractor=_ScriptedExtractor([expected]), now_fn=_fixed_now)
    state = agent.create_initial_state(customer, session)

    result = agent.process_turn(
        state,
        "AC se paani tapak raha hai, flat Metro Pillar 42 ke opposite hai, 4 se 6 evening slot rakh do.",
    )

    assert result.is_complete is True
    assert result.repair_details.appliance_problem == "AC se paani tapak raha hai"
    assert result.repair_details.address_landmark == "Opposite Metro Pillar 42"
    assert result.repair_details.preferred_time_slot == "16:00-18:00"


def test_only_appliance_problem_provided() -> None:
    """4. Providing only appliance problem leaves other fields missing without fabrication."""
    customer = _make_customer()
    session = _make_session(language=Language.ENGLISH)
    partial = RepairDetails(appliance_problem="Microwave is not heating food")
    agent = DetailAgent(extractor=_ScriptedExtractor([partial]), now_fn=_fixed_now)
    state = agent.create_initial_state(customer, session)

    result = agent.process_turn(state, "My microwave is not heating food.")

    assert result.is_complete is False
    assert result.repair_details.appliance_problem == "Microwave is not heating food"
    assert result.repair_details.address_landmark is None
    assert result.repair_details.preferred_time_slot is None
    assert result.repair_details.needs_clarification is True
    assert result.repair_details.missing_fields == [
        "address_landmark",
        "preferred_time_slot",
    ]
    assert result.follow_up_question is not None


def test_multiple_details_across_separate_messages() -> None:
    """5. Details supplied across multiple turns merge without losing earlier info."""
    customer = _make_customer()
    session = _make_session(language=Language.ENGLISH)
    turn1 = RepairDetails(appliance_problem="RO water purifier leaking")
    turn2 = RepairDetails(
        address_landmark="Near Apollo Pharmacy",
        preferred_time_slot="09:00-11:00",
    )
    agent = DetailAgent(extractor=_ScriptedExtractor([turn1, turn2]), now_fn=_fixed_now)
    state = agent.create_initial_state(customer, session)

    r1 = agent.process_turn(state, "My RO water purifier is leaking.")
    assert r1.is_complete is False

    r2 = agent.process_turn(
        r1.state,
        "Near Apollo Pharmacy, and morning 9 to 11 works.",
        current_details=r1.repair_details,
    )
    assert r2.is_complete is True
    assert r2.repair_details.appliance_problem == "RO water purifier leaking"
    assert r2.repair_details.address_landmark == "Near Apollo Pharmacy"
    assert r2.repair_details.preferred_time_slot == "09:00-11:00"


def test_ambiguous_preferred_time_requests_clarification() -> None:
    """6. Ambiguous time like 'sometime after lunch' triggers clarification, not guessing."""
    customer = _make_customer()
    session = _make_session(language=Language.ENGLISH)
    ambiguous = RepairDetails(
        appliance_problem="Dishwasher not draining",
        address_landmark="Behind State Bank",
        preferred_time_slot=None,
        needs_clarification=True,
        missing_fields=["preferred_time_slot"],
        clarification_reason="Customer gave ambiguous time 'sometime after lunch, maybe'.",
    )
    agent = DetailAgent(extractor=_ScriptedExtractor([ambiguous]), now_fn=_fixed_now)
    state = agent.create_initial_state(customer, session)

    result = agent.process_turn(
        state,
        "Dishwasher is not draining, behind State Bank. Come sometime after lunch, maybe.",
    )

    assert result.is_complete is False
    assert result.repair_details.preferred_time_slot is None
    assert result.repair_details.needs_clarification is True
    assert "preferred_time_slot" in result.repair_details.missing_fields
    assert result.follow_up_question is not None
    assert "time slot" in result.follow_up_question.lower()


def test_customer_corrects_previously_supplied_answer() -> None:
    """7. Customer correction overwrites previously supplied detail."""
    customer = _make_customer()
    session = _make_session(language=Language.ENGLISH)
    turn1 = RepairDetails(
        appliance_problem="TV has no sound",
        address_landmark="Near City Mall",
        preferred_time_slot="09:00-11:00",
    )
    turn2 = RepairDetails(
        appliance_problem="TV has no sound",
        address_landmark="Near City Mall",
        preferred_time_slot="16:00-18:00",
    )
    agent = DetailAgent(extractor=_ScriptedExtractor([turn1, turn2]), now_fn=_fixed_now)
    state = agent.create_initial_state(customer, session)

    r1 = agent.process_turn(
        state, "TV has no sound, near City Mall, 9 to 11 AM."
    )
    r2 = agent.process_turn(
        r1.state,
        "Sorry, actually make the time 4 to 6 PM instead of morning.",
        current_details=r1.repair_details,
    )

    assert r2.is_complete is True
    assert r2.repair_details.preferred_time_slot == "16:00-18:00"


def test_customer_revises_initial_confirmation_to_reschedule() -> None:
    """8. 'Actually, I will not be home.' overrides initial CONFIRM to RESCHEDULE."""
    customer = _make_customer()
    session = _make_session(language=Language.ENGLISH, choice=CustomerChoice.CONFIRM)
    revision = RepairDetails(
        appliance_problem="AC not cooling",
        address_landmark="Near Metro Station",
        preferred_time_slot=None,
        needs_clarification=True,
        missing_fields=["preferred_time_slot"],
        intent_revision=CustomerChoice.RESCHEDULE,
        revision_reason="Customer stated they will not be home tomorrow.",
    )
    agent = DetailAgent(extractor=_ScriptedExtractor([revision]), now_fn=_fixed_now)
    state = agent.create_initial_state(customer, session)
    assert state.customer_choice == CustomerChoice.CONFIRM

    result = agent.process_turn(
        state,
        "AC is not cooling, near Metro Station. Actually, I will not be home.",
        call_session=session,
    )

    assert result.intent_revised is True
    assert result.state.customer_choice == CustomerChoice.RESCHEDULE
    assert session.customer_choice == CustomerChoice.RESCHEDULE
    assert result.is_complete is False
    assert result.follow_up_question is not None
    assert "reschedule" in result.follow_up_question.lower()


def test_missing_landmark_asks_for_landmark() -> None:
    """9. Missing landmark flags address_landmark and asks customer for it."""
    customer = _make_customer()
    session = _make_session(language=Language.ENGLISH)
    missing_landmark = RepairDetails(
        appliance_problem="Refrigerator compressor loud",
        address_landmark=None,
        preferred_time_slot="14:00-16:00",
    )
    agent = DetailAgent(
        extractor=_ScriptedExtractor([missing_landmark]), now_fn=_fixed_now
    )
    state = agent.create_initial_state(customer, session)

    result = agent.process_turn(
        state, "Refrigerator compressor is loud, 2 to 4 PM works."
    )

    assert result.is_complete is False
    assert result.repair_details.missing_fields == ["address_landmark"]
    assert result.follow_up_question is not None
    assert "landmark" in result.follow_up_question.lower()


def test_invalid_or_incomplete_llm_output_handled_gracefully() -> None:
    """10. Invalid structured output from LangChain runnable is caught safely."""
    customer = _make_customer()
    session = _make_session(language=Language.ENGLISH)
    bad_chain = RunnableLambda(lambda _: {"unexpected_extra_field": "bad"})
    extractor = LangChainDetailExtractor(chain=bad_chain)
    agent = DetailAgent(extractor=extractor, now_fn=_fixed_now)
    state = agent.create_initial_state(customer, session)

    result = agent.process_turn(state, "My AC is broken.")

    assert result.is_complete is False
    assert result.error is not None
    assert result.repair_details.needs_clarification is True
    assert result.follow_up_question is not None
    assert result.state.extracted_appliance_problem is None


def test_llm_api_failure_handled_gracefully() -> None:
    """11. LLM/API exception is caught without crashing or fabricating data."""
    customer = _make_customer()
    session = _make_session(language=Language.HINDI)
    agent = DetailAgent(
        extractor=_ScriptedExtractor([RuntimeError("Gemini API timeout")]),
        now_fn=_fixed_now,
    )
    state: RepairState = agent.create_initial_state(customer, session)

    result = agent.process_turn(state, "Mera fridge kharab hai.")

    assert result.is_complete is False
    assert result.error == "Gemini API timeout"
    assert result.repair_details.appliance_problem is None
    assert result.follow_up_question is not None
    assert "Maaf kijiye" in result.follow_up_question
