"""Tests for the Streamlit phone-keypad IVR call simulator adapter."""

from __future__ import annotations

from app.frontend.simulator_service import (
    create_simulation_context,
    derive_agent_statuses,
    end_call,
    execute_workflow_turn,
    receive_call,
    resume_human_decision,
    step_ivr_keypad,
)
from app.schemas import BackfillOutcomeStatus, BookingStatus, CallStatus, HumanDecisionAction


def test_ivr_keypad_language_then_confirm_and_schedule() -> None:
    """IVR sequence: ringing -> receive -> press 2 -> press 1 -> details -> scheduled."""
    ctx = create_simulation_context()
    assert ctx.ivr_stage == "ringing"
    assert ctx.call_phase == "Ringing"

    ctx = receive_call(ctx)
    assert ctx.ivr_stage == "language"
    assert len(ctx.chat_messages) == 1

    # Invalid key repeats language prompt
    ctx = step_ivr_keypad(ctx, "9", use_live_llm=False)
    assert ctx.ivr_stage == "language"
    assert ctx.invalid_attempts == 1

    # Press 2 -> English -> 3 appointment options prompt
    ctx = step_ivr_keypad(ctx, "2", use_live_llm=False)
    assert ctx.ivr_stage == "appointment"
    assert "Press 1 to confirm" in ctx.chat_messages[-1][1]

    # Press 1 -> Confirm -> asks for repair details
    ctx = step_ivr_keypad(ctx, "1", use_live_llm=False)
    assert ctx.ivr_stage == "details"

    ctx = execute_workflow_turn(
        ctx,
        customer_message="My washing machine is making a loud noise. My house is near the metro station. Afternoon is preferable.",
        use_live_llm=False,
    )
    assert ctx.error_message is None
    assert ctx.call_phase == "Completed"
    res = ctx.graph_result
    assert res is not None and res["workflow_status"] == "completed"
    statuses = derive_agent_statuses(ctx)
    assert statuses["Calling Agent"] == "Completed"
    assert statuses["Detail Agent"] == "Completed"
    assert statuses["Decision Agent"] == "Completed"


def test_end_call_while_ringing_records_no_answer_and_calls_waitlist() -> None:
    """End Call while ringing records No Answer and rings the first waitlist customer without scheduling yet."""
    ctx = create_simulation_context()
    assert ctx.ivr_stage == "ringing"

    ctx = end_call(ctx, use_live_llm=False)
    assert ctx.error_message is None
    assert ctx.is_backfill_call is True
    assert ctx.ivr_stage == "ringing"
    assert ctx.call_phase == "Ringing"
    assert ctx.customer.customer_id == "CUST-101"
    assert ctx.graph_result["schedule_decision"].technician_schedules["TECH-002"].assignments == []
    assert "CUST-101" in ctx.chat_messages[-1][1]


def test_not_at_home_after_confirm_cancels_without_human_escalation() -> None:
    """Pressing 1 then saying 'I am not at home' cancels the visit and notifies customer."""
    ctx = create_simulation_context()
    ctx = receive_call(ctx)
    ctx = step_ivr_keypad(ctx, "2", use_live_llm=False)
    ctx = step_ivr_keypad(ctx, "1", use_live_llm=False)
    ctx = execute_workflow_turn(
        ctx,
        customer_message="I am not at home",
        use_live_llm=False,
    )
    assert ctx.error_message is None
    assert ctx.is_interrupted is False
    assert ctx.call_phase == "Completed"
    res = ctx.graph_result
    assert res is not None
    assert res["workflow_status"] == "completed"
    assert res["visit"].booking_status == BookingStatus.CANCELLED
    assert res["human_escalation_required"] is False
    assert "cancelled" in ctx.chat_messages[-1][1].lower()


def test_ivr_keypad_hindi_then_cancel_triggers_backfill() -> None:
    """IVR sequence: cancel moves to ringing CUST-101 -> receive -> accept -> details -> scheduled."""
    ctx = create_simulation_context()
    ctx = receive_call(ctx)
    ctx = step_ivr_keypad(ctx, "1", use_live_llm=False)
    assert ctx.ivr_stage == "appointment"
    assert "confirm karne ke liye 1 dabayein" in ctx.chat_messages[-1][1]

    ctx = step_ivr_keypad(ctx, "2", use_live_llm=False)
    assert ctx.is_backfill_call is True
    assert ctx.ivr_stage == "ringing"
    assert ctx.customer.customer_id == "CUST-101"

    # Waitlist customer answers, selects English (2), accepts (1), and provides details
    ctx = receive_call(ctx)
    ctx = step_ivr_keypad(ctx, "2", use_live_llm=False)
    assert "Press 1 if you would like to take this slot" in ctx.chat_messages[-1][1]
    ctx = step_ivr_keypad(ctx, "1", use_live_llm=False)
    assert ctx.ivr_stage == "details"

    ctx = execute_workflow_turn(
        ctx,
        customer_message="My washing machine is leaking water, near Hanuman temple, 11:00-13:00 works.",
        use_live_llm=False,
    )
    assert ctx.error_message is None
    assert ctx.call_phase == "Completed"
    bf = ctx.graph_result["backfill_result"]
    assert bf is not None
    assert bf.status == BackfillOutcomeStatus.REPLACEMENT_SCHEDULED


def test_ivr_keypad_confirm_then_burning_smell_escalates_and_resumes() -> None:
    """IVR sequence: receive -> press 2 -> press 1 -> burning smell -> human escalation -> resume."""
    ctx = create_simulation_context()
    ctx = receive_call(ctx)
    ctx = step_ivr_keypad(ctx, "2", use_live_llm=False)
    ctx = step_ivr_keypad(ctx, "1", use_live_llm=False)
    ctx = execute_workflow_turn(
        ctx,
        customer_message="There is a burning smell coming from my washing machine.",
        use_live_llm=False,
    )
    assert ctx.is_interrupted is True
    assert ctx.call_phase == "Escalated"
    assert derive_agent_statuses(ctx)["Human Escalation"] == "Escalated"

    ctx = resume_human_decision(
        ctx,
        action=HumanDecisionAction.REJECT_SCHEDULE.value,
        notes="Safety hold.",
        use_live_llm=False,
    )
    assert ctx.is_interrupted is False
    assert ctx.call_phase == "Completed"
    assert ctx.graph_result["workflow_status"] == "human_rejected"


def test_empty_customer_message_handled_gracefully() -> None:
    """Empty message in details stage sets error_message without crashing."""
    ctx = create_simulation_context()
    ctx = receive_call(ctx)
    ctx = step_ivr_keypad(ctx, "2", use_live_llm=False)
    ctx = step_ivr_keypad(ctx, "1", use_live_llm=False)
    ctx = execute_workflow_turn(ctx, customer_message="   ", use_live_llm=False)
    assert ctx.error_message is not None
    assert ctx.graph_result is None


def test_dont_call_me_again_during_details_triggers_opt_out() -> None:
    """Natural-language opt-out during details sets voice_call_opt_out=True and ends call."""
    ctx = create_simulation_context()
    ctx = receive_call(ctx)
    ctx = step_ivr_keypad(ctx, "1", use_live_llm=False)
    ctx = step_ivr_keypad(ctx, "1", use_live_llm=False)
    ctx = execute_workflow_turn(
        ctx,
        customer_message="Dont call me again",
        use_live_llm=False,
    )
    assert ctx.error_message is None
    assert ctx.call_phase == "Opted Out"
    assert ctx.customer.contact_preferences.voice_call_opt_out is True
    assert ctx.graph_result.get("repair_details") is None


def test_booked_slot_1pm_to_3pm_suggests_alternate_and_recovers() -> None:
    """Asking for booked slot 1:00pm - 3pm informs customer and schedules alternate slot."""
    ctx = create_simulation_context()
    ctx = receive_call(ctx)
    ctx = step_ivr_keypad(ctx, "2", use_live_llm=False)
    ctx = step_ivr_keypad(ctx, "1", use_live_llm=False)
    ctx = execute_workflow_turn(
        ctx,
        customer_message="Washing machine noisy, near metro, 1:00pm - 3pm",
        use_live_llm=False,
    )
    assert ctx.error_message is None
    assert ctx.is_interrupted is False
    assert ctx.ivr_stage == "details"
    assert ctx.call_phase == "Awaiting Response"
    assert "13:00-15:00" in ctx.chat_messages[-1][1]
    assert "already booked" in ctx.chat_messages[-1][1].lower()
    assert "14:00-16:00" in ctx.chat_messages[-1][1]

    # Customer picks an available alternate slot
    ctx = execute_workflow_turn(
        ctx,
        customer_message="Okay, 14:00-16:00 works",
        use_live_llm=False,
    )
    assert ctx.error_message is None
    assert ctx.call_phase == "Completed"
    assert ctx.graph_result["workflow_status"] == "completed"


def test_vague_time_after_lunch_asks_cross_question_without_escalation() -> None:
    """Vague time like 'come after lunch' asks a cross-question instead of escalating."""
    ctx = create_simulation_context()
    ctx = receive_call(ctx)
    ctx = step_ivr_keypad(ctx, "2", use_live_llm=False)
    ctx = step_ivr_keypad(ctx, "1", use_live_llm=False)
    ctx = execute_workflow_turn(
        ctx,
        customer_message="Washing machine is noisy, near metro, come after lunch",
        use_live_llm=False,
    )
    assert ctx.error_message is None
    assert ctx.is_interrupted is False
    assert ctx.ivr_stage == "details"
    assert ctx.call_phase == "Awaiting Response"
    assert "specific time slot" in ctx.chat_messages[-1][1].lower()
    assert "14:00-16:00" in ctx.chat_messages[-1][1]

    ctx = execute_workflow_turn(
        ctx,
        customer_message="14:00-16:00",
        use_live_llm=False,
    )
    assert ctx.error_message is None
    assert ctx.call_phase == "Completed"
    assert ctx.graph_result["workflow_status"] == "completed"


def test_customer_selection_and_unique_call_and_thread_ids() -> None:
    """Selecting different customers/visits produces independent call_id and thread_id."""
    c1 = create_simulation_context(visit_id="VIS-001")
    c2 = create_simulation_context(visit_id="VIS-003")
    c1_reset = create_simulation_context(visit_id="VIS-001")

    assert c1.customer.customer_id == "CUST-001"
    assert c2.customer.customer_id == "CUST-003"
    assert c1.call_id != c2.call_id
    assert c1.call_id != c1_reset.call_id
    assert c1.thread_id != c2.thread_id
    assert c1.thread_id != c1_reset.thread_id
