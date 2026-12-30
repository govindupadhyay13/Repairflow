"""Minimal dark-theme Streamlit Call Simulator for RepairFlow AI (Live Gemini)."""

from __future__ import annotations

import html
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import streamlit as st
import streamlit.components.v1 as components

from app.frontend.db_viewer import fetch_database_snapshot
from app.frontend.simulator_service import (
    SimulationContext,
    create_simulation_context,
    derive_agent_statuses,
    end_call,
    execute_workflow_turn,
    get_ui_slot_status,
    list_selectable_visits,
    receive_call,
    step_ivr_keypad,
)
from app.schemas import BookingStatus, HumanDecisionAction

st.set_page_config(
    page_title="RepairFlow AI — Call Simulator",
    page_icon="📞",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
      .stApp {
        background-color: #0b0f17;
        color: #e2e8f0;
      }
      .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2rem;
        max-width: 1280px;
      }
      .rf-card {
        background-color: #131a26;
        border: 1px solid #232d3f;
        border-radius: 10px;
        padding: 14px 16px;
        margin-bottom: 12px;
      }
      .rf-badge {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
        border: 1px solid #334155;
        background-color: #1e293b;
        color: #cbd5e1;
      }
      .rf-status-pending { color: #94a3b8; border-color: #334155; background-color: #1a2232; }
      .rf-status-running { color: #93c5fd; border-color: #3b82f6; background-color: rgba(59,130,246,0.14); }
      .rf-status-completed { color: #6ee7b7; border-color: #10b981; background-color: rgba(16,185,129,0.14); }
      .rf-status-escalated { color: #fca5a5; border-color: #ef4444; background-color: rgba(239,68,68,0.16); }
      .rf-chat-box {
        background-color: #0e1420;
        border: 1px solid #232d3f;
        border-radius: 10px;
        padding: 14px;
        min-height: 290px;
        max-height: 410px;
        overflow-y: auto;
        margin-bottom: 12px;
      }
      .rf-bubble-row-agent { display: flex; justify-content: flex-start; margin-bottom: 10px; }
      .rf-bubble-row-customer { display: flex; justify-content: flex-end; margin-bottom: 10px; }
      .rf-bubble-agent {
        max-width: 82%;
        background-color: #192233;
        border: 1px solid #2a374f;
        border-radius: 10px 10px 10px 2px;
        padding: 10px 12px;
        font-size: 0.9rem;
        color: #e2e8f0;
      }
      .rf-bubble-customer {
        max-width: 82%;
        background-color: #1d3557;
        border: 1px solid #2b4c7e;
        border-radius: 10px 10px 2px 10px;
        padding: 10px 12px;
        font-size: 0.9rem;
        color: #f8fafc;
      }
      .rf-bubble-meta { font-size: 0.72rem; color: #94a3b8; margin-bottom: 3px; }
      .rf-kv-label { font-size: 0.74rem; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.04em; }
      .rf-kv-val { font-size: 0.92rem; color: #f1f5f9; margin-bottom: 6px; }
      .rf-esc-box {
        background-color: rgba(239, 68, 68, 0.12);
        border: 1px solid #ef4444;
        border-radius: 10px;
        padding: 14px 16px;
        margin-bottom: 12px;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


def _status_class(status: str) -> str:
    lower = status.lower()
    if lower == "completed":
        return "rf-status-completed"
    if lower in {"escalated", "opted out", "no answer"}:
        return "rf-status-escalated"
    if lower in {"ringing", "running", "connected", "awaiting response"}:
        return "rf-status-running"
    return "rf-status-pending"


if "rf_ctx" not in st.session_state:
    st.session_state.rf_ctx = create_simulation_context()
if "rf_last_spoken_idx" not in st.session_state:
    st.session_state.rf_last_spoken_idx = -1


def _on_reset_call() -> None:
    vid = st.session_state.get("visit_selector")
    st.session_state.rf_ctx = create_simulation_context(visit_id=vid)
    st.session_state.rf_last_spoken_idx = -1
    st.session_state["cust_msg_input"] = ""


def _on_visit_change() -> None:
    vid = st.session_state.get("visit_selector")
    st.session_state.rf_ctx = create_simulation_context(visit_id=vid)
    st.session_state.rf_last_spoken_idx = -1
    st.session_state["cust_msg_input"] = ""


def _on_receive_call() -> None:
    receive_call(st.session_state.rf_ctx)


def _on_end_call() -> None:
    end_call(st.session_state.rf_ctx, use_live_llm=True)


def _on_keypad_press(key: str) -> None:
    step_ivr_keypad(st.session_state.rf_ctx, key, use_live_llm=True)


def _on_send_message() -> None:
    msg = st.session_state.get("cust_msg_input", "")
    execute_workflow_turn(st.session_state.rf_ctx, customer_message=msg, use_live_llm=True)
    if st.session_state.rf_ctx.error_message is None:
        st.session_state["cust_msg_input"] = ""


def _on_submit_operator() -> None:
    action_val = st.session_state.get("op_action_select", HumanDecisionAction.REJECT_SCHEDULE.value)
    op_notes = st.session_state.get("op_notes_input", "")
    resume_human_decision(
        st.session_state.rf_ctx,
        action=action_val,
        notes=op_notes,
        use_live_llm=True,
    )


ctx: SimulationContext = st.session_state.rf_ctx

# Header
h_left, h_cust, h_mid, h_right = st.columns([2.6, 2.0, 0.7, 0.9])
with h_left:
    st.markdown(
        "<h2 style='margin-bottom:2px;'>RepairFlow AI</h2>"
        "<div style='color:#94a3b8; font-size:0.95rem; margin-bottom:10px;'>"
        "<em>Intelligent Appliance Repair Coordination System</em></div>",
        unsafe_allow_html=True,
    )
with h_cust:
    visit_choices = list_selectable_visits()
    visit_ids = [v[0] for v in visit_choices]
    visit_labels = dict(visit_choices)
    default_idx = visit_ids.index("VIS-002") if "VIS-002" in visit_ids else 0
    st.selectbox(
        "Customer / Visit",
        options=visit_ids,
        index=default_idx,
        format_func=lambda vid: visit_labels.get(vid, vid),
        key="visit_selector",
        on_change=_on_visit_change,
    )
with h_mid:
    st.markdown("<div style='height:18px;'></div>", unsafe_allow_html=True)
    voice_enabled = st.toggle("Voice", value=True, key="voice_toggle")
with h_right:
    st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)
    st.button("Reset Call", key="reset_call_btn", on_click=_on_reset_call, use_container_width=True)

if ctx.error_message:
    st.error(ctx.error_message)

left_col, right_col = st.columns([1.15, 1.0], gap="large")

with left_col:
    st.subheader("Call Simulator")

    phase_cls = _status_class(ctx.call_phase)
    header_tag = "Waiting-List Outreach" if ctx.is_backfill_call else f"Visit {ctx.visit.visit_id}"
    st.markdown(
        f"""
        <div class='rf-card'>
          <div style='display:flex; justify-content:space-between; align-items:center; margin-bottom:6px;'>
            <div>
              <strong>{html.escape(ctx.customer.name)}</strong>
              <span style='color:#94a3b8; font-size:0.85rem;'>({html.escape(ctx.customer.customer_id)})</span>
            </div>
            <span class='rf-badge {phase_cls}'>{html.escape(ctx.call_phase)}</span>
          </div>
          <div style='color:#cbd5e1; font-size:0.85rem;'>
            <strong>{html.escape(header_tag)}</strong> &bull;
            {html.escape(ctx.visit.appliance_type.value.replace('_', ' ').title())} &bull;
            {ctx.visit.appointment_date.isoformat()} ({html.escape(ctx.visit.preferred_slot.value)})
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Conversation Bubbles
    bubble_html = ["<div class='rf-chat-box'>"]
    if ctx.ivr_stage == "ringing" and not ctx.chat_messages:
        bubble_html.append(
            "<div class='rf-bubble-row-agent'><div class='rf-bubble-agent'>"
            "<div class='rf-bubble-meta'>Incoming Call</div>"
            "<div>Phone is ringing... Press <strong>Receive Call</strong> to answer or "
            "<strong>End Call</strong> to simulate No Answer.</div>"
            "</div></div>"
        )
    for speaker, text in ctx.chat_messages:
        is_agent = speaker != "Customer"
        row_cls = "rf-bubble-row-agent" if is_agent else "rf-bubble-row-customer"
        b_cls = "rf-bubble-agent" if is_agent else "rf-bubble-customer"
        bubble_html.append(
            f"<div class='{row_cls}'><div class='{b_cls}'>"
            f"<div class='rf-bubble-meta'>{html.escape(speaker)}</div>"
            f"<div>{html.escape(text)}</div>"
            f"</div></div>"
        )
    bubble_html.append("</div>")
    st.markdown("".join(bubble_html), unsafe_allow_html=True)

    # Phone-style Receive Call / End Call buttons
    if ctx.ivr_stage not in {"completed", "escalated"}:
        c_recv, c_end = st.columns(2)
        c_recv.button(
            "📞 Receive Call",
            key="receive_call_btn",
            on_click=_on_receive_call,
            disabled=(ctx.ivr_stage != "ringing"),
            use_container_width=True,
            type="primary",
        )
        c_end.button(
            "📵 End Call",
            key="end_call_btn",
            on_click=_on_end_call,
            use_container_width=True,
        )

    # Phone-style 3x4 Keypad during IVR stages
    if ctx.ivr_stage in {"language", "appointment"}:
        if ctx.ivr_stage == "language":
            cap = "Dial Keypad — Select language (1 Hindi / 2 English)"
        elif ctx.is_backfill_call:
            cap = "Dial Keypad — Press 1 to accept vacant slot, or 2 to decline"
        else:
            cap = "Dial Keypad — Press 1 Confirm, 2 Cancel, or 3 Reschedule"
        st.caption(cap)
        keypad_rows = [
            ["1", "2", "3"],
            ["4", "5", "6"],
            ["7", "8", "9"],
            ["*", "0", "#"],
        ]
        _, pad_col, _ = st.columns([1, 2, 1])
        with pad_col:
            for row in keypad_rows:
                kcols = st.columns(3)
                for idx, key in enumerate(row):
                    kcols[idx].button(
                        key,
                        key=f"kp_{ctx.ivr_stage}_{key}",
                        on_click=_on_keypad_press,
                        args=(key,),
                        use_container_width=True,
                    )

    # Customer Text Input (always mounted, enabled once IVR option 1 or 3 is selected)
    st.text_input(
        "Customer Response",
        key="cust_msg_input",
        disabled=(ctx.ivr_stage != "details"),
        placeholder=(
            "Type customer message (Hindi, English, or Hinglish)..."
            if ctx.ivr_stage == "details"
            else "Complete IVR selection above to type a response..."
        ),
    )
    st.button(
        "Send",
        key="send_msg_btn",
        on_click=_on_send_message,
        disabled=(ctx.ivr_stage != "details"),
        use_container_width=True,
        type="primary",
    )
    if ctx.ivr_stage in {"completed", "escalated"}:
        st.info("Call ended. Press **Reset Call** above to start a new simulation.")


with right_col:
    st.subheader("Live Workflow Monitor")

    agent_statuses = derive_agent_statuses(ctx)
    status_rows = []
    for name, st_val in agent_statuses.items():
        cls = _status_class(st_val)
        status_rows.append(
            f"<div style='display:flex; justify-content:space-between; align-items:center; "
            f"padding:6px 0; border-bottom:1px solid #1e293b;'>"
            f"<span>{html.escape(name)}</span>"
            f"<span class='rf-badge {cls}'>{html.escape(st_val)}</span>"
            f"</div>"
        )
    st.markdown(f"<div class='rf-card'>{''.join(status_rows)}</div>", unsafe_allow_html=True)

    avail_slots, booked_slots = get_ui_slot_status(ctx)
    avail_badges = " ".join(
        f"<span class='rf-badge rf-status-completed' style='margin:2px;'>{html.escape(s)}</span>"
        for s in avail_slots
    )
    booked_badges = " ".join(
        f"<span class='rf-badge rf-status-escalated' style='margin:2px;'>{html.escape(s)}</span>"
        for s in booked_slots
    )
    st.markdown(
        f"""
        <div class='rf-card'>
          <div style='font-weight:600; margin-bottom:8px;'>Slot Availability</div>
          <div class='rf-kv-label'>Available Slots</div>
          <div style='margin-bottom:8px;'>{avail_badges or '<span style="color:#94a3b8;">None</span>'}</div>
          <div class='rf-kv-label'>Already Booked / Unavailable</div>
          <div>{booked_badges or '<span style="color:#94a3b8;">None</span>'}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    res = ctx.graph_result or {}

    if ctx.is_interrupted or res.get("human_escalation_required"):
        esc_reason = (
            (ctx.interrupt_payload or {}).get("reason")
            or res.get("human_escalation_reason")
            or "Escalated for human review."
        )
        esc_source = (
            (ctx.interrupt_payload or {}).get("source")
            or res.get("human_escalation_source")
            or "workflow"
        )
        st.markdown(
            f"""
            <div class='rf-esc-box'>
              <div style='font-weight:700; color:#fca5a5; margin-bottom:4px;'>
                HUMAN ESCALATION ({html.escape(str(esc_source))})
              </div>
              <div style='color:#fee2e2; font-size:0.92rem;'>{html.escape(str(esc_reason))}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if ctx.ivr_stage in {"completed", "escalated"}:
            st.info("Call ended. Press **Reset Call** above to start a new simulation.")

    if ctx.customer.contact_preferences.voice_call_opt_out:
        st.markdown(
            """
            <div class='rf-esc-box'>
              <div style='font-weight:700; color:#fca5a5; margin-bottom:4px;'>
                VOICE CALL OPT-OUT RECORDED
              </div>
              <div style='color:#fee2e2; font-size:0.9rem;'>
                Customer requested no further calls (<code>voice_call_opt_out = true</code>).
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    details = res.get("repair_details")
    visit_obj = res.get("visit")
    if (
        details is not None
        and not ctx.customer.contact_preferences.voice_call_opt_out
        and not (visit_obj is not None and visit_obj.booking_status == BookingStatus.CANCELLED)
    ):
        st.markdown(
            f"""
            <div class='rf-card'>
              <div style='font-weight:600; margin-bottom:8px;'>Extracted Customer Details</div>
              <div class='rf-kv-label'>Appliance Problem</div>
              <div class='rf-kv-val'>{html.escape(details.appliance_problem or 'Not provided')}</div>
              <div class='rf-kv-label'>Address Landmark</div>
              <div class='rf-kv-val'>{html.escape(details.address_landmark or 'Not provided')}</div>
              <div class='rf-kv-label'>Preferred Time Slot</div>
              <div class='rf-kv-val'>{html.escape(details.preferred_time_slot or 'Not provided')}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    bf = res.get("backfill_result")
    if bf is not None:
        rep_id = bf.replacement_visit.visit_id if bf.replacement_visit else "None"
        rep_cust = bf.replacement_visit.customer_id if bf.replacement_visit else "None"
        st.markdown(
            f"""
            <div class='rf-card'>
              <div style='font-weight:600; margin-bottom:8px;'>Waiting-List Backfill</div>
              <div class='rf-kv-label'>Status</div>
              <div class='rf-kv-val'>{html.escape(bf.status.value)}</div>
              <div class='rf-kv-label'>Replacement Visit & Customer</div>
              <div class='rf-kv-val'>{html.escape(rep_id)} &bull; {html.escape(rep_cust)}</div>
              <div class='rf-kv-label'>Reason</div>
              <div class='rf-kv-val'>{html.escape(bf.reason)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    decision = res.get("schedule_decision")
    if decision is not None:
        all_assignments = [
            a for sched in decision.technician_schedules.values() for a in sched.assignments
        ]
        if all_assignments:
            tech_names = {t.technician_id: t.name for t in ctx.technicians}
            cards = ["<div class='rf-card'><div style='font-weight:600; margin-bottom:8px;'>Scheduling Decision</div>"]
            for a in all_assignments:
                t_name = tech_names.get(a.technician_id, a.technician_id)
                cards.append(
                    f"<div style='padding:6px 0; border-bottom:1px solid #1e293b;'>"
                    f"<div><strong>{html.escape(t_name)}</strong> ({html.escape(a.technician_id)}) &rarr; "
                    f"<strong>{html.escape(a.customer_id)}</strong> ({html.escape(a.visit_id)})</div>"
                    f"<div style='color:#cbd5e1; font-size:0.85rem;'>"
                    f"{a.appointment_date.isoformat()} &bull; {html.escape(a.time_slot.value)} &bull; "
                    f"{html.escape(a.allocation_status.value)}</div>"
                    f"<div style='color:#94a3b8; font-size:0.82rem;'>{html.escape(a.decision_reason)}</div>"
                    f"</div>"
                )
            cards.append("</div>")
            st.markdown("".join(cards), unsafe_allow_html=True)

    with st.expander("Execution Details"):
        if res:
            st.write("**Workflow Status:**", res.get("workflow_status"))
            st.write("**Execution History:**", res.get("execution_history", []))
            if res.get("errors"):
                st.write("**Errors:**", res.get("errors"))
        else:
            st.write("Awaiting IVR input.")

# ------------------------------------------------------------------
# Live Database & Execution Logs Section (PostgreSQL + MongoDB)
# ------------------------------------------------------------------
st.divider()
with st.expander("Database & Execution Logs (PostgreSQL & MongoDB)", expanded=False):
    db_c1, db_c2 = st.columns([2, 1])
    with db_c1:
        cust_options = ["All"] + [f"CUST-00{i}" for i in range(1, 10)] + ["CUST-010", "CUST-101", "CUST-102", "CUST-103", "CUST-104"]
        selected_cust = st.selectbox(
            "Filter by Customer ID",
            options=cust_options,
            index=0,
            key="db_customer_filter",
        )
    with db_c2:
        st.markdown("<div style='height:27px;'></div>", unsafe_allow_html=True)
        refresh_db = st.button("Refresh DB View", key="refresh_db_btn", use_container_width=True)

    if refresh_db or "rf_db_snap" not in st.session_state or st.session_state.get("rf_db_filter") != selected_cust:
        st.session_state.rf_db_snap = fetch_database_snapshot(customer_filter=selected_cust)
        st.session_state.rf_db_filter = selected_cust

    snap = st.session_state.rf_db_snap
    pg_badge = (
        "<span class='rf-badge rf-status-completed'>PostgreSQL: Connected</span>"
        if snap.postgres_connected
        else f"<span class='rf-badge rf-status-escalated'>PostgreSQL: Disconnected ({html.escape(snap.postgres_error or 'error')})</span>"
    )
    mg_badge = (
        "<span class='rf-badge rf-status-completed'>MongoDB: Connected</span>"
        if snap.mongo_connected
        else f"<span class='rf-badge rf-status-escalated'>MongoDB: Disconnected ({html.escape(snap.mongo_error or 'error')})</span>"
    )
    st.markdown(f"<div style='margin-bottom:10px;'>{pg_badge} {mg_badge}</div>", unsafe_allow_html=True)

    pg_tab, mongo_tab = st.tabs(["PostgreSQL Records", "MongoDB Records"])
    with pg_tab:
        st.caption("Customers")
        st.dataframe(snap.customers, use_container_width=True, hide_index=True)
        st.caption("Visits")
        st.dataframe(snap.visits, use_container_width=True, hide_index=True)
        st.caption("Technicians")
        st.dataframe(snap.technicians, use_container_width=True, hide_index=True)
        st.caption("Waiting List")
        st.dataframe(snap.waiting_list, use_container_width=True, hide_index=True)
        st.caption("Call Outcomes (call_responses)")
        st.dataframe(snap.call_responses, use_container_width=True, hide_index=True)
        st.caption("Final Schedule")
        st.dataframe(snap.final_schedule, use_container_width=True, hide_index=True)
        if snap.outreach_attempts:
            st.caption("Waiting-List Outreach Attempts")
            st.dataframe(snap.outreach_attempts, use_container_width=True, hide_index=True)

    with mongo_tab:
        st.caption(f"Call Transcripts ({len(snap.call_transcripts)})")
        st.dataframe(
            [
                {
                    "call_id": d.get("call_id"),
                    "customer_id": d.get("customer_id"),
                    "visit_id": d.get("visit_id"),
                    "language": d.get("selected_language"),
                    "call_status": d.get("call_status"),
                    "turns": len(d.get("conversation_history") or []),
                }
                for d in snap.call_transcripts
            ],
            use_container_width=True,
            hide_index=True,
        )
        st.caption(f"Extracted Customer Details ({len(snap.extracted_details)})")
        st.dataframe(snap.extracted_details, use_container_width=True, hide_index=True)
        st.caption(f"Agent Decision Logs ({len(snap.agent_decision_logs)})")
        st.dataframe(snap.agent_decision_logs, use_container_width=True, hide_index=True)
        st.caption(f"Human Escalations ({len(snap.human_escalations)})")
        st.dataframe(snap.human_escalations, use_container_width=True, hide_index=True)

# Speak the latest agent prompt once via browser Web Speech API
if voice_enabled and ctx.chat_messages:
    agent_indices = [
        idx for idx, (speaker, _) in enumerate(ctx.chat_messages) if speaker == "Agent"
    ]
    if agent_indices and agent_indices[-1] > st.session_state.rf_last_spoken_idx:
        latest_idx = agent_indices[-1]
        latest_text = ctx.chat_messages[latest_idx][1]
        st.session_state.rf_last_spoken_idx = latest_idx
        tts_lang = "hi-IN" if ctx.selected_language_key == "1" else "en-IN"
        components.html(
            f"""
            <script>
              (function() {{
                const synth = window.parent.speechSynthesis || window.speechSynthesis;
                if (!synth) return;
                synth.cancel();
                const utter = new SpeechSynthesisUtterance({json.dumps(latest_text)});
                utter.lang = {json.dumps(tts_lang)};
                utter.rate = 1.0;
                synth.speak(utter);
              }})();
            </script>
            """,
            height=0,
        )
