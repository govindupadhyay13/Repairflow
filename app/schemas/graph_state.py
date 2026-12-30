"""Shared LangGraph workflow state and human-in-the-loop decision schemas."""

from __future__ import annotations

import operator
from datetime import date
from enum import Enum
from typing import Annotated, Any, Optional, TypedDict

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.backfill import BackfillAttempt, BackfillResult
from app.schemas.call import CallSession
from app.schemas.customer import Customer, WaitingListEntry
from app.schemas.decision import CustomerInteractionInput, ScheduleDecision
from app.schemas.details import DetailAgentResult, RepairDetails
from app.schemas.knowledge import KnowledgeAgentResult
from app.schemas.state import ConversationTurn, RepairState
from app.schemas.technician import Technician
from app.schemas.visit import TimeSlot, Visit


class HumanDecisionAction(str, Enum):
    """Supported human-in-the-loop resolution actions."""

    APPROVE_SCHEDULE = "approve_schedule"
    REJECT_SCHEDULE = "reject_schedule"
    REQUEST_MORE_INFO = "request_more_info"
    MANUAL_RESCHEDULE = "manual_reschedule"
    NEEDS_FOLLOW_UP = "needs_follow_up"


class HumanDecision(BaseModel):
    """Validated human-in-the-loop decision supplied upon graph resumption."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    action: HumanDecisionAction
    reviewer: str = Field(default="human_operator", min_length=1)
    notes: Optional[str] = None
    manual_slot: Optional[TimeSlot] = None


class RepairGraphState(TypedDict, total=False):
    """Shared state passed across LangGraph nodes with safe list-append reducers."""

    workflow_id: str
    call_id: Optional[str]
    customer_id: str
    visit_id: Optional[str]
    customer: Optional[Customer]
    visit: Optional[Visit]
    customers: list[Customer]
    visits: list[Visit]
    technicians: list[Technician]
    waiting_list: list[WaitingListEntry]
    interactions: dict[str, CustomerInteractionInput]
    appointment_date: Optional[date]

    # Simulated text-based interaction inputs
    calling_answered: bool
    calling_inputs: list[str]
    customer_messages: list[str]
    message_cursor: int
    allow_no_answer_backfill: bool
    backfill_inputs: dict[str, dict[str, Any]]

    # Agent outputs
    call_session: Optional[CallSession]
    repair_state: Optional[RepairState]
    detail_result: Optional[DetailAgentResult]
    repair_details: Optional[RepairDetails]
    knowledge_result: Optional[KnowledgeAgentResult]
    backfill_result: Optional[BackfillResult]
    backfill_attempts: Annotated[list[BackfillAttempt], operator.add]
    schedule_decision: Optional[ScheduleDecision]

    # Accumulated histories & status
    conversation_history: Annotated[list[ConversationTurn], operator.add]
    workflow_status: str
    human_escalation_required: bool
    human_escalation_reason: Optional[str]
    human_escalation_source: Optional[str]
    human_decision: Optional[HumanDecision]
    persistence_outcomes: Annotated[list[dict[str, Any]], operator.add]
    errors: Annotated[list[str], operator.add]
    execution_history: Annotated[list[str], operator.add]
