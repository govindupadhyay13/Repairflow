"""Thin backend adapter connecting the Streamlit call simulator to RepairFlow AI."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, time
from typing import Any, Callable, Optional
from uuid import uuid4
from zoneinfo import ZoneInfo

from langgraph.types import Command

from app.agents.calling_agent import APPOINTMENT_PROMPTS, CallingAgent
from app.config import settings
from app.orchestration.backfill import BACKFILL_AVAILABILITY_PROMPTS
from app.orchestration.workflow import build_repairflow_graph, get_slot_availability
from app.schemas import (
    BookingStatus,
    CallStatus,
    Customer,
    Language,
    Technician,
    Visit,
    WaitingListEntry,
    WaitingListStatus,
)
from app.services.telephony_simulator import SimulatedTelephonyProvider
from app.utils import load_all_datasets


@dataclass
class SimulationContext:
    """Holds datasets, IVR step state, and live LangGraph state for one call."""

    customer: Customer
    visit: Visit
    technicians: list[Technician]
    waiting_list: list[WaitingListEntry]
    call_id: str
    thread_id: str
    ivr_stage: str = "ringing"  # ringing | language | appointment | details | completed | escalated
    selected_language_key: Optional[str] = None
    ivr_choice_key: Optional[str] = None
    invalid_attempts: int = 0
    chat_messages: list[tuple[str, str]] = field(default_factory=list)
    customer_messages: list[str] = field(default_factory=list)
    backfill_inputs: dict[str, dict[str, Any]] = field(default_factory=dict)
    call_phase: str = "Ringing"  # Ringing | Connected | Awaiting Response | No Answer | Completed | Escalated | Opted Out
    graph_result: Optional[dict[str, Any]] = None
    is_interrupted: bool = False
    interrupt_payload: Optional[dict[str, Any]] = None
    error_message: Optional[str] = None
    # Interactive FIFO waiting-list outreach state
    is_backfill_call: bool = False
    original_customer: Optional[Customer] = None
    original_visit: Optional[Visit] = None
    original_calling_answered: bool = True
    original_calling_inputs: list[str] = field(default_factory=list)
    original_customer_messages: list[str] = field(default_factory=list)
    backfill_queue_idx: int = 0


def _default_now_fn(customer: Optional[Customer] = None) -> Callable[[], datetime]:
    tz = ZoneInfo(settings.timezone)
    hour, minute = 11, 30
    if customer and customer.contact_preferences.preferred_call_window:
        try:
            start_str = customer.contact_preferences.preferred_call_window.split("-")[0]
            h, m = (int(x) for x in start_str.split(":"))
            hour, minute = h, m
        except Exception:
            pass
    dt = datetime.combine(settings.service_date, time(hour, minute), tzinfo=tz)
    return lambda: dt


def list_selectable_visits() -> list[tuple[str, str]]:
    """Return (visit_id, display_label) pairs for all booked visits."""
    datasets = load_all_datasets()
    cust_map = {c.customer_id: c for c in datasets.customers}
    items: list[tuple[str, str]] = []
    for v in datasets.visits:
        c = cust_map.get(v.customer_id)
        cname = c.name if c else v.customer_id
        app_label = v.appliance_type.value.replace("_", " ").title()
        items.append((v.visit_id, f"{v.visit_id} — {cname} ({app_label}, {v.preferred_slot.value})"))
    return items


def create_simulation_context(visit_id: Optional[str] = None) -> SimulationContext:
    """Initialize a fresh call simulation in Ringing state until Receive Call is pressed."""
    datasets = load_all_datasets()
    target_id = visit_id or "VIS-002"
    visit = next((v for v in datasets.visits if v.visit_id == target_id), datasets.visits[1])
    customer = next(c for c in datasets.customers if c.customer_id == visit.customer_id)
    ordered_wl = sorted(
        [w for w in datasets.waiting_list if w.waiting_status in (WaitingListStatus.WAITING, WaitingListStatus.NOTIFIED)],
        key=lambda w: w.queue_position,
    )
    uid = uuid4().hex[:8].upper()
    return SimulationContext(
        customer=customer,
        visit=visit,
        technicians=datasets.technicians,
        waiting_list=ordered_wl,
        call_id=f"CALL-UI-{uid}",
        thread_id=f"ui-call-{visit.visit_id}-{uid}",
        ivr_stage="ringing",
        chat_messages=[],
        backfill_inputs={},
        call_phase="Ringing",
    )


_GRAPH_CACHE: dict[tuple[bool, int, int], Any] = {}


def _get_graph(ctx: SimulationContext, *, use_live_llm: bool = True) -> Any:
    customer = ctx.original_customer or ctx.customer
    now_fn = _default_now_fn(customer)
    sample_dt = now_fn()
    cache_key = (use_live_llm, sample_dt.hour, sample_dt.minute)
    if cache_key not in _GRAPH_CACHE:
        if use_live_llm:
            _GRAPH_CACHE[cache_key] = build_repairflow_graph(now_fn=now_fn)
        else:
            from app.orchestration.demo_doubles import (
                OfflineDemoExtractor,
                OfflineDemoKnowledgeGenerator,
                OfflineDemoRetriever,
            )

            _GRAPH_CACHE[cache_key] = build_repairflow_graph(
                detail_extractor=OfflineDemoExtractor(),
                knowledge_retriever=OfflineDemoRetriever(),
                knowledge_generator=OfflineDemoKnowledgeGenerator(),
                now_fn=now_fn,
            )
    return _GRAPH_CACHE[cache_key]


def _start_next_waiting_list_call(
    ctx: SimulationContext,
    *,
    reason_prefix: str,
    use_live_llm: bool = True,
) -> SimulationContext:
    """Schedule/ring the next FIFO waiting-list customer without fabricating their details."""
    if ctx.original_customer is None:
        ctx.original_customer = ctx.customer
        ctx.original_visit = ctx.visit

    if ctx.backfill_queue_idx >= len(ctx.waiting_list):
        # All waiting-list customers were contacted; run backfill coordinator to finalize exhausted result
        ctx.customer = ctx.original_customer
        ctx.visit = ctx.original_visit
        ctx.is_backfill_call = False
        return _run_graph_now(
            ctx,
            calling_answered=ctx.original_calling_answered,
            calling_inputs=ctx.original_calling_inputs,
            customer_messages=ctx.original_customer_messages,
            use_waiting_list=ctx.waiting_list,
            use_live_llm=use_live_llm,
        )

    wl = ctx.waiting_list[ctx.backfill_queue_idx]
    ctx.is_backfill_call = True
    ctx.customer = Customer(
        customer_id=wl.customer_id,
        name=wl.name,
        phone=wl.phone,
        location=wl.location,
    )
    ctx.selected_language_key = None
    ctx.ivr_choice_key = None
    ctx.invalid_attempts = 0
    ctx.customer_messages = []
    ctx.ivr_stage = "ringing"
    ctx.call_phase = "Ringing"
    ctx.chat_messages.append(
        (
            "Agent",
            f"{reason_prefix} Calling next waiting-list customer #{wl.queue_position}: "
            f"{wl.name} ({wl.customer_id}) to ask if they are ready for the {ctx.original_visit.preferred_slot.value} slot.",
        )
    )
    return ctx


def receive_call(ctx: SimulationContext) -> SimulationContext:
    """Answer the incoming call and play the initial CallingAgent IVR greeting."""
    ctx.error_message = None
    if ctx.ivr_stage != "ringing":
        return ctx
    greeting = CallingAgent(
        telephony=SimulatedTelephonyProvider(output_fn=lambda _: None)
    ).build_initial_greeting()
    ctx.ivr_stage = "language"
    ctx.call_phase = "Connected"
    ctx.chat_messages.append(("Agent", greeting))
    return ctx


def end_call(
    ctx: SimulationContext,
    *,
    use_live_llm: bool = True,
) -> SimulationContext:
    """End or decline the call. If ringing, records No Answer and calls next waitlist customer."""
    ctx.error_message = None
    if ctx.ivr_stage in {"completed", "escalated"}:
        return ctx

    if ctx.ivr_stage == "ringing":
        if not ctx.is_backfill_call:
            ctx.original_customer = ctx.customer
            ctx.original_visit = ctx.visit
            ctx.original_calling_answered = False
            ctx.original_calling_inputs = []
            ctx.original_customer_messages = []
            # Record No-Answer for original customer via CallingAgent (without pre-filled backfill)
            _run_graph_now(
                ctx,
                calling_answered=False,
                calling_inputs=[],
                customer_messages=[],
                use_waiting_list=[],
                use_live_llm=use_live_llm,
                finalize_ui=False,
            )
            if ctx.waiting_list:
                return _start_next_waiting_list_call(
                    ctx,
                    reason_prefix="Customer did not answer the call (No Answer).",
                    use_live_llm=use_live_llm,
                )
            ctx.ivr_stage = "completed"
            ctx.call_phase = "No Answer"
            ctx.chat_messages.append(("Agent", "Customer did not answer the call (No Answer)."))
            return ctx

        # Backfill customer did not answer -> record no_answer and call next FIFO customer
        wl = ctx.waiting_list[ctx.backfill_queue_idx]
        ctx.backfill_inputs[wl.customer_id] = {"answered": False}
        ctx.backfill_queue_idx += 1
        return _start_next_waiting_list_call(
            ctx,
            reason_prefix=f"{wl.name} ({wl.customer_id}) did not answer.",
            use_live_llm=use_live_llm,
        )

    ctx.ivr_stage = "completed"
    ctx.call_phase = "Completed"
    ctx.chat_messages.append(("Agent", "Call ended by customer."))
    return ctx


def step_ivr_keypad(
    ctx: SimulationContext,
    key: str,
    *,
    use_live_llm: bool = True,
) -> SimulationContext:
    """Process a single phone keypad press following CallingAgent's exact IVR sequence."""
    ctx.error_message = None
    ctx.chat_messages.append(("Customer", key))

    if ctx.ivr_stage == "language":
        if key in {"1", "2"}:
            ctx.selected_language_key = key
            ctx.invalid_attempts = 0
            ctx.ivr_stage = "appointment"
            lang = Language.HINDI if key == "1" else Language.ENGLISH
            if ctx.is_backfill_call:
                slot_val = (ctx.original_visit or ctx.visit).preferred_slot.value
                prompt = BACKFILL_AVAILABILITY_PROMPTS[lang].format(slot=slot_val)
            else:
                prompt = APPOINTMENT_PROMPTS[lang]
            ctx.chat_messages.append(("Agent", prompt))
            ctx.call_phase = "Awaiting Response"
            return ctx

        ctx.invalid_attempts += 1
        if ctx.invalid_attempts >= 3:
            ctx.ivr_stage = "escalated"
            ctx.call_phase = "Escalated"
            ctx.error_message = "Maximum invalid IVR attempts reached during language selection."
            ctx.chat_messages.append(("Agent", "Maximum invalid attempts reached. Ending call."))
            return ctx

        ctx.chat_messages.append(
            ("Agent", "Invalid selection. For Hindi, press 1. For English, press 2.")
        )
        return ctx

    if ctx.ivr_stage == "appointment":
        lang = Language.HINDI if ctx.selected_language_key == "1" else Language.ENGLISH
        valid_keys = {"1", "2"} if ctx.is_backfill_call else {"1", "2", "3"}
        if key in valid_keys:
            ctx.ivr_choice_key = key
            ctx.invalid_attempts = 0

            if ctx.is_backfill_call:
                wl = ctx.waiting_list[ctx.backfill_queue_idx]
                if key == "2":
                    ctx.backfill_inputs[wl.customer_id] = {
                        "answered": True,
                        "ivr_inputs": [ctx.selected_language_key or "2", "2"],
                    }
                    ctx.backfill_queue_idx += 1
                    return _start_next_waiting_list_call(
                        ctx,
                        reason_prefix=f"{wl.name} ({wl.customer_id}) declined the slot.",
                        use_live_llm=use_live_llm,
                    )
                ctx.ivr_stage = "details"
                ctx.call_phase = "Awaiting Response"
                prompt = (
                    "Dhanyavaad! Kripya apni appliance problem, ghar ke paas ka landmark, "
                    "aur preferred time slot batayein."
                    if lang == Language.HINDI
                    else "Great! Please share your appliance issue, nearby landmark, and preferred time slot."
                )
                ctx.chat_messages.append(("Agent", prompt))
                return ctx

            if key == "2":
                # Original customer cancelled -> record cancellation, then call next waitlist customer
                ctx.original_customer = ctx.customer
                ctx.original_visit = ctx.visit
                ctx.original_calling_answered = True
                ctx.original_calling_inputs = [ctx.selected_language_key or "2", "2"]
                ctx.original_customer_messages = []
                _run_graph_now(
                    ctx,
                    calling_answered=True,
                    calling_inputs=ctx.original_calling_inputs,
                    customer_messages=[],
                    use_waiting_list=[],
                    use_live_llm=use_live_llm,
                    finalize_ui=False,
                )
                if ctx.waiting_list:
                    return _start_next_waiting_list_call(
                        ctx,
                        reason_prefix="Appointment cancelled.",
                        use_live_llm=use_live_llm,
                    )
                ctx.ivr_stage = "completed"
                ctx.call_phase = "Completed"
                ctx.chat_messages.append(("Agent", "Your repair appointment for tomorrow has been cancelled."))
                return ctx

            ctx.ivr_stage = "details"
            ctx.call_phase = "Awaiting Response"
            if lang == Language.HINDI:
                prompt = (
                    "Dhanyavaad. Kripya apni appliance problem, ghar ke paas ka landmark, "
                    "aur preferred time slot batayein."
                    if key == "1"
                    else "Theek hai, reschedule ke liye kripya appliance problem, landmark, aur naya preferred slot batayein."
                )
            else:
                prompt = (
                    "Thank you. Please describe your appliance issue, a nearby landmark, "
                    "and your preferred time slot."
                    if key == "1"
                    else "Sure, to reschedule please share your appliance issue, nearby landmark, and new preferred time slot."
                )
            ctx.chat_messages.append(("Agent", prompt))
            return ctx

        ctx.invalid_attempts += 1
        if ctx.invalid_attempts >= 3:
            ctx.ivr_stage = "escalated"
            ctx.call_phase = "Escalated"
            ctx.error_message = "Maximum invalid IVR attempts reached during appointment selection."
            ctx.chat_messages.append(("Agent", "Maximum invalid attempts reached. Ending call."))
            return ctx

        slot_val = (ctx.original_visit or ctx.visit).preferred_slot.value
        retry_prompt = (
            BACKFILL_AVAILABILITY_PROMPTS[lang].format(slot=slot_val)
            if ctx.is_backfill_call
            else APPOINTMENT_PROMPTS[lang]
        )
        ctx.chat_messages.append(("Agent", f"Invalid option. {retry_prompt}"))
        return ctx

    ctx.error_message = "Keypad input is only active during IVR prompts."
    return ctx


def execute_workflow_turn(
    ctx: SimulationContext,
    *,
    customer_message: Optional[str] = None,
    calling_answered: bool = True,
    use_live_llm: bool = True,
) -> SimulationContext:
    """Invoke the RepairFlow LangGraph workflow using live Gemini."""
    ctx.error_message = None
    if customer_message is not None:
        cleaned = customer_message.strip()
        if not cleaned:
            ctx.error_message = "Please enter a customer response before sending."
            return ctx
        ctx.customer_messages.append(cleaned)
        if not ctx.chat_messages or ctx.chat_messages[-1] != ("Customer", cleaned):
            ctx.chat_messages.append(("Customer", cleaned))

    if ctx.is_backfill_call:
        wl = ctx.waiting_list[ctx.backfill_queue_idx]
        ctx.backfill_inputs[wl.customer_id] = {
            "answered": True,
            "ivr_inputs": [ctx.selected_language_key or "2", ctx.ivr_choice_key or "1"],
            "detail_messages": list(ctx.customer_messages),
        }
        return _run_graph_now(
            ctx,
            calling_answered=ctx.original_calling_answered,
            calling_inputs=ctx.original_calling_inputs,
            customer_messages=ctx.original_customer_messages,
            use_waiting_list=ctx.waiting_list,
            use_live_llm=use_live_llm,
            finalize_ui=True,
        )

    calling_inputs = (
        [ctx.selected_language_key or "2", ctx.ivr_choice_key or "1"]
        if calling_answered
        else []
    )
    return _run_graph_now(
        ctx,
        calling_answered=calling_answered,
        calling_inputs=calling_inputs,
        customer_messages=list(ctx.customer_messages),
        use_waiting_list=[],
        use_live_llm=use_live_llm,
        finalize_ui=True,
    )


def _run_graph_now(
    ctx: SimulationContext,
    *,
    calling_answered: bool,
    calling_inputs: list[str],
    customer_messages: list[str],
    use_waiting_list: list[WaitingListEntry],
    use_live_llm: bool,
    finalize_ui: bool = True,
) -> SimulationContext:
    target_customer = ctx.original_customer or ctx.customer
    target_visit = ctx.original_visit or ctx.visit

    initial_state = {
        "workflow_id": f"WF-UI-{target_visit.visit_id}-{ctx.call_id}",
        "call_id": ctx.call_id,
        "customer_id": target_customer.customer_id,
        "visit_id": target_visit.visit_id,
        "customer": target_customer,
        "visit": target_visit,
        "customers": [target_customer],
        "visits": [target_visit],
        "technicians": ctx.technicians,
        "waiting_list": use_waiting_list,
        "interactions": {},
        "appointment_date": target_visit.appointment_date,
        "calling_answered": calling_answered,
        "calling_inputs": calling_inputs,
        "customer_messages": customer_messages,
        "message_cursor": 0,
        "allow_no_answer_backfill": True,
        "backfill_inputs": ctx.backfill_inputs,
        "conversation_history": [],
        "backfill_attempts": [],
        "errors": [],
        "execution_history": [],
        "persistence_outcomes": [],
    }

    try:
        graph = _get_graph(ctx, use_live_llm=use_live_llm)
        thread_id = f"{ctx.thread_id}-{len(customer_messages)}-{len(ctx.backfill_inputs)}-{int(calling_answered)}"
        ctx.thread_id = thread_id
        result = graph.invoke(initial_state, config={"configurable": {"thread_id": thread_id}})
        ctx.graph_result = result
        if not finalize_ui:
            return ctx

        if not ctx.is_backfill_call and result.get("customer") is not None:
            ctx.customer = result["customer"]

        detail_res = result.get("detail_result")
        needs_slot_clarification = (
            detail_res is not None
            and detail_res.repair_details.needs_clarification
            and result.get("human_escalation_source") not in {"safety", "knowledge_agent", "calling_agent", "detail_agent"}
        )

        if "__interrupt__" in result and needs_slot_clarification:
            ctx.is_interrupted = False
            ctx.interrupt_payload = None
            ctx.ivr_stage = "details"
            ctx.call_phase = "Awaiting Response"
            result["human_escalation_required"] = False
            result["human_escalation_reason"] = None
            result["human_escalation_source"] = None
            ctx.chat_messages.append(("Agent", detail_res.response_text))
        elif "__interrupt__" in result:
            ctx.is_interrupted = True
            ctx.interrupt_payload = dict(result["__interrupt__"][0].value)
            ctx.ivr_stage = "escalated"
            ctx.call_phase = "Escalated"
            reason = ctx.interrupt_payload.get("reason", "Escalated to human operator.")
            ctx.chat_messages.append(("Agent", f"Escalating to human specialist: {reason}"))
        else:
            ctx.is_interrupted = False
            ctx.interrupt_payload = None
            status = result.get("workflow_status", "")
            call_sess = result.get("call_session")
            is_opted_out = (
                status == "opted_out"
                or ctx.customer.contact_preferences.voice_call_opt_out
                or (call_sess is not None and call_sess.call_status == CallStatus.OPTED_OUT)
            )
            bf = result.get("backfill_result")
            if is_opted_out:
                hist = result.get("conversation_history") or []
                reply = (
                    hist[-1].content
                    if hist and hist[-1].role == "assistant"
                    else "You have been opted out of further automated voice calls."
                )
                ctx.chat_messages.append(("Agent", reply))
            elif bf is not None:
                ctx.chat_messages.append(("Agent", f"Backfill result: {bf.reason}"))
            elif (
                result.get("visit") is not None
                and result["visit"].booking_status == BookingStatus.CANCELLED
            ):
                hist = result.get("conversation_history") or []
                agent_msgs = [t.content for t in hist if t.role == "assistant"]
                reply = (
                    agent_msgs[-1]
                    if agent_msgs
                    else "Since you will not be at home, your repair appointment has been cancelled."
                )
                ctx.chat_messages.append(("Agent", reply))
            elif result.get("detail_result") and getattr(result["detail_result"], "response_text", None):
                ctx.chat_messages.append(("Agent", result["detail_result"].response_text))
            elif result.get("knowledge_result"):
                ctx.chat_messages.append(("Agent", result["knowledge_result"].answer))

            if is_opted_out:
                ctx.ivr_stage = "completed"
                ctx.call_phase = "Opted Out"
            elif result.get("human_escalation_required"):
                ctx.ivr_stage = "escalated"
                ctx.call_phase = "Escalated"
            elif status in {"completed", "human_approved", "human_rejected", "manual_rescheduled", "waiting_list_exhausted"}:
                ctx.ivr_stage = "completed"
                ctx.call_phase = "Completed"
            else:
                ctx.call_phase = "Awaiting Response"
    except Exception as exc:
        ctx.error_message = f"Workflow execution failed: {exc}"
        ctx.call_phase = "Escalated"

    return ctx


def resume_human_decision(
    ctx: SimulationContext,
    *,
    action: str,
    notes: str = "",
    use_live_llm: bool = True,
) -> SimulationContext:
    """Resume an interrupted LangGraph execution with a human operator decision."""
    ctx.error_message = None
    if not ctx.is_interrupted:
        ctx.error_message = "No active human escalation is awaiting resumption."
        return ctx

    try:
        graph = _get_graph(ctx, use_live_llm=use_live_llm)
        resumed = graph.invoke(
            Command(
                resume={
                    "action": action,
                    "reviewer": "demo_operator",
                    "notes": notes.strip() or f"Operator selected {action}.",
                }
            ),
            config={"configurable": {"thread_id": ctx.thread_id}},
        )
        ctx.graph_result = resumed
        ctx.is_interrupted = False
        ctx.interrupt_payload = None
        ctx.ivr_stage = "completed"
        ctx.call_phase = "Completed"
        ctx.chat_messages.append(("Agent", f"Operator decision recorded: {action}."))
    except Exception as exc:
        ctx.error_message = f"Failed to resume escalation: {exc}"
    return ctx


def get_ui_slot_status(ctx: SimulationContext) -> tuple[list[str], list[str]]:
    """Return (available_slot_strings, booked_slot_strings) for the active visit."""
    target_visit = ctx.original_visit or ctx.visit
    avail, booked = get_slot_availability(target_visit, ctx.technicians, [])
    return [s.value for s in avail], [s.value for s in booked]


def derive_agent_statuses(ctx: SimulationContext) -> dict[str, str]:
    """Derive monitor statuses from the actual LangGraph execution result."""
    statuses = {
        "Calling Agent": "Running" if ctx.ivr_stage in {"language", "appointment"} else "Pending",
        "Detail Agent": "Running" if ctx.ivr_stage == "details" and ctx.graph_result is None else "Pending",
        "Knowledge Agent": "Pending",
        "Decision Agent": "Pending",
        "Human Escalation": "Pending",
    }
    if ctx.is_backfill_call:
        statuses["Waiting-List Backfill"] = "Running"
    res = ctx.graph_result
    if res is None:
        return statuses

    history = set(res.get("execution_history") or [])
    if "calling_node" in history:
        statuses["Calling Agent"] = "Completed"
    if "detail_node" in history:
        statuses["Detail Agent"] = "Completed"
    if "knowledge_node" in history:
        statuses["Knowledge Agent"] = "Completed"
    if "waiting_list_backfill_node" in history:
        statuses["Waiting-List Backfill"] = "Completed"
    if "decision_node" in history:
        statuses["Decision Agent"] = "Completed"
    if ctx.is_interrupted or res.get("human_escalation_required"):
        statuses["Human Escalation"] = "Escalated"
    elif "human_escalation_node" in history:
        statuses["Human Escalation"] = "Completed"
    return statuses
