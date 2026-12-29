"""Preliminary shared workflow state schema for future LangGraph orchestration."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.customer import Language, PriorityLevel
from app.schemas.visit import ApplianceType, TimeSlot


class CallStatus(str, Enum):
    """Status of the automated outreach call."""

    NOT_STARTED = "not_started"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    NO_ANSWER = "no_answer"
    BUSY = "busy"
    FAILED = "failed"
    OPTED_OUT = "opted_out"
    SKIPPED_OPT_OUT = "skipped_opt_out"
    SKIPPED_OUTSIDE_WINDOW = "skipped_outside_window"


class CustomerChoice(str, Enum):
    """Decision expressed by the customer during coordination."""

    CONFIRM = "confirm"
    RESCHEDULE = "reschedule"
    CANCEL = "cancel"
    OPT_OUT = "opt_out"
    ESCALATE = "escalate"
    UNDECIDED = "undecided"


class FinalDecision(str, Enum):
    """Terminal coordination outcome for a repair visit."""

    PENDING = "pending"
    CONFIRMED = "confirmed"
    RESCHEDULED = "rescheduled"
    CANCELLED = "cancelled"
    ESCALATED_TO_HUMAN = "escalated_to_human"


class ConversationTurn(BaseModel):
    """Single message turn in a customer-agent conversation."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    role: Literal["assistant", "customer", "system"]
    content: str = Field(..., min_length=1)
    timestamp: Optional[datetime] = None


class ExtractedDetails(BaseModel):
    """Structured details extracted from the customer conversation."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    appliance_type: Optional[ApplianceType] = None
    problem_description: Optional[str] = None
    address_landmark: Optional[str] = None
    preferred_slot: Optional[TimeSlot] = None
    urgency_level: Optional[PriorityLevel] = None
    additional_notes: Optional[str] = None


class RepairState(BaseModel):
    """Shared state schema for coordinating a repair visit (LangGraph-ready)."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    customer_id: str = Field(..., min_length=1)
    visit_id: Optional[str] = None
    call_status: CallStatus = CallStatus.NOT_STARTED
    customer_choice: Optional[CustomerChoice] = None
    conversation_history: list[ConversationTurn] = Field(default_factory=list)
    customer_language: Language = Language.ENGLISH
    extracted_appliance_problem: Optional[str] = None
    address_landmark: Optional[str] = None
    preferred_time_slot: Optional[TimeSlot] = None
    urgency_level: PriorityLevel = PriorityLevel.MEDIUM
    extracted_details: ExtractedDetails = Field(default_factory=ExtractedDetails)
    final_decision: FinalDecision = FinalDecision.PENDING
    decision_reason: Optional[str] = None
    human_escalation_required: bool = False
    escalation_reason: Optional[str] = None
