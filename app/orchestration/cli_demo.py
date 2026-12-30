"""Text-based CLI entry point for deterministic, live-LLM, and integrated runs."""

from __future__ import annotations

import argparse
from datetime import datetime, time
from typing import Any, Callable, Optional
from zoneinfo import ZoneInfo

from langgraph.types import Command

from app.config import settings
from app.main import RepairFlowApplication
from app.orchestration.demo_doubles import (
    OfflineDemoExtractor,
    OfflineDemoKnowledgeGenerator,
    OfflineDemoRetriever,
)
from app.orchestration.workflow import build_repairflow_graph
from app.schemas import HumanDecisionAction
from app.utils import load_all_datasets


def _default_now_fn() -> Callable[[], datetime]:
    tz = ZoneInfo(settings.timezone)
    service_dt = datetime.combine(settings.service_date, time(10, 0), tzinfo=tz)
    return lambda: service_dt


def _prompt_interactive_inputs(
    default_inputs: list[str], default_messages: list[str]
) -> tuple[bool, list[str], list[str]]:
    ans_raw = input("Did the customer answer the call? [Y/n]: ").strip().lower()
    answered = ans_raw not in {"n", "no"}
    if not answered:
        return False, [], []

    lang = input("Language IVR key (1=Hindi, 2=English) [2]: ").strip() or "2"
    choice = input(
        "Appointment IVR key (1=Confirm, 2=Cancel, 3=Reschedule) [1]: "
    ).strip() or "1"

    collected_messages: list[str] = []
    if choice in {"1", "3"}:
        msg = input("Enter customer repair message: ").strip()
        if msg:
            collected_messages.append(msg)
        else:
            collected_messages = list(default_messages)
    return True, [lang, choice], collected_messages


def run_demo(
    scenario: str = "success",
    interactive: bool = False,
    live_llm: bool = False,
    mode: Optional[str] = None,
    human_action: str = HumanDecisionAction.APPROVE_SCHEDULE.value,
    now_fn: Optional[Callable[[], datetime]] = None,
) -> dict[str, Any]:
    """Run a complete text-based LangGraph workflow demonstration.

    Modes:
      - ``deterministic``: Offline simulation using deterministic test doubles and
        in-memory checkpointing (no external LLM or database required).
      - ``live-llm``: Live Gemini LLM + ChromaDB calls with in-memory workflow
        checkpointing (does not imply live PostgreSQL/MongoDB persistence).
      - ``integrated``: Full ``RepairFlowApplication(startup_mode="strict")`` with
        live Gemini/ChromaDB and required PostgreSQL + MongoDB persistence.
    """
    resolved_mode = mode or ("live-llm" if live_llm else "deterministic")
    if resolved_mode not in {"deterministic", "live-llm", "integrated"}:
        raise ValueError(f"Unsupported mode '{resolved_mode}'.")

    clock = now_fn or _default_now_fn()
    datasets = load_all_datasets()
    customer = datasets.customers[0]
    visit = datasets.visits[0]

    if scenario == "success":
        messages = ["AC not cooling properly, near Hanuman temple, 11:00-13:00 works."]
        calling_inputs = ["2", "1"]
        waiting_list = []
        backfill_inputs: dict[str, dict[str, Any]] = {}
    elif scenario == "backfill":
        messages = []
        calling_inputs = ["2", "2"]  # Original customer declines
        waiting_list = datasets.waiting_list
        backfill_inputs = {
            datasets.waiting_list[0].customer_id: {
                "answered": True,
                "ivr_inputs": ["2", "1"],
                "detail_messages": [
                    "AC not cooling properly, near Hanuman temple, 11:00-13:00 works."
                ],
            }
        }
    else:
        messages = ["My AC has a burning smell!"]
        calling_inputs = ["2", "1"]
        waiting_list = []
        backfill_inputs = {}

    calling_answered = True
    if interactive:
        calling_answered, calling_inputs, messages = _prompt_interactive_inputs(
            calling_inputs, messages
        )

    initial_state = {
        "workflow_id": f"WF-{scenario.upper()}",
        "customer_id": customer.customer_id,
        "visit_id": visit.visit_id,
        "customer": customer,
        "visit": visit,
        "customers": datasets.customers,
        "visits": datasets.visits,
        "technicians": datasets.technicians,
        "waiting_list": waiting_list,
        "interactions": {},
        "appointment_date": visit.appointment_date,
        "calling_answered": calling_answered,
        "calling_inputs": calling_inputs,
        "customer_messages": messages,
        "message_cursor": 0,
        "allow_no_answer_backfill": True,
        "backfill_inputs": backfill_inputs,
        "conversation_history": [],
        "backfill_attempts": [],
        "errors": [],
        "execution_history": [],
        "persistence_outcomes": [],
    }

    thread_id = f"demo-{resolved_mode}-{scenario}-{int(clock().timestamp())}"
    config = {"configurable": {"thread_id": thread_id}}

    app_handle: Optional[RepairFlowApplication] = None
    try:
        if resolved_mode == "integrated":
            app_handle = RepairFlowApplication(
                startup_mode="strict",
                now_fn=clock,
            )
            graph = app_handle.graph
            backend_label = app_handle.checkpointer_handle.backend
        else:
            use_live = resolved_mode == "live-llm"
            graph = build_repairflow_graph(
                detail_extractor=None if use_live else OfflineDemoExtractor(),
                knowledge_retriever=None if use_live else OfflineDemoRetriever(),
                knowledge_generator=None if use_live else OfflineDemoKnowledgeGenerator(),
                now_fn=clock,
            )
            backend_label = "memory"

        print(f"Mode: {resolved_mode} | Checkpointer: {backend_label}")
        result = graph.invoke(initial_state, config=config)
        print("Execution history:", result.get("execution_history"))
        print("Workflow status:", result.get("workflow_status"))

        if "__interrupt__" in result:
            intr = result["__interrupt__"][0]
            print("PAUSED FOR HUMAN INTERVENTION:", intr.value)
            action = human_action
            notes = f"Operator selected {action}."
            if interactive:
                action = (
                    input(
                        "Enter human action "
                        "(approve_schedule/reject_schedule/request_more_info/manual_reschedule/needs_follow_up): "
                    ).strip()
                    or action
                )
                notes = input("Enter operator notes: ").strip() or notes

            resumed = graph.invoke(
                Command(
                    resume={
                        "action": action,
                        "reviewer": "cli_operator",
                        "notes": notes,
                    }
                ),
                config=config,
            )
            print("Resumed status:", resumed.get("workflow_status"))
            print("Final execution history:", resumed.get("execution_history"))
            return resumed

        decision = result.get("schedule_decision")
        if decision:
            print(f"\n=== Proposed Schedule ({decision.appointment_date}) ===")
            for tid, sched in decision.technician_schedules.items():
                print(
                    f"Technician {tid} ({sched.technician_name}): "
                    f"{len(sched.assignments)} assignment(s)"
                )
                for a in sched.assignments:
                    print(
                        f"  - {a.visit_id} | {a.customer_id} | "
                        f"{a.time_slot.value} | {a.allocation_status.value}"
                    )
        return result
    finally:
        if app_handle is not None:
            app_handle.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="RepairFlow AI LangGraph CLI Runner")
    parser.add_argument(
        "--scenario",
        choices=["success", "escalate", "backfill"],
        default="success",
        help="Demo scenario to run.",
    )
    parser.add_argument(
        "--mode",
        choices=["deterministic", "live-llm", "integrated"],
        default=None,
        help=(
            "Execution mode: deterministic (offline test doubles), "
            "live-llm (live Gemini/ChromaDB, in-memory state), or "
            "integrated (strict PostgreSQL + MongoDB + live Gemini)."
        ),
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Prompt for IVR inputs, customer message, and operator decision via terminal.",
    )
    parser.add_argument(
        "--live-llm",
        action="store_true",
        help="Shortcut for --mode live-llm (live Gemini/ChromaDB without requiring DBs).",
    )
    parser.add_argument(
        "--human-action",
        choices=[a.value for a in HumanDecisionAction],
        default=HumanDecisionAction.APPROVE_SCHEDULE.value,
        help="Human action to apply when resuming an escalated demo.",
    )
    args = parser.parse_args()
    run_demo(
        scenario=args.scenario,
        interactive=args.interactive,
        live_llm=args.live_llm,
        mode=args.mode,
        human_action=args.human_action,
    )


if __name__ == "__main__":
    main()
