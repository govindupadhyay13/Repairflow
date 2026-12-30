"""Pydantic schemas for Level 5 Decision Agent and proposed schedules."""

from __future__ import annotations

from datetime import date
from enum import Enum
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.call import CallSession
from app.schemas.details import DetailAgentResult, RepairDetails
from app.schemas.knowledge import KnowledgeAgentResult
from app.schemas.visit import ApplianceType, TimeSlot


class AllocationStatus(str, Enum):
    """Outcome status for visits, waiting-list entries, and escalations."""

    SCHEDULED = "scheduled"
    RESCHEDULED = "rescheduled"
    WAITING_LIST_ASSIGNED = "waiting_list_assigned"
    PENDING_DETAILS = "pending_details"
    UNASSIGNED = "unassigned"
    HUMAN_ESCALATION = "human_escalation"
    CANCELLED = "cancelled"
    NO_ANSWER = "no_answer"
    OPTED_OUT = "opted_out"


class CustomerInteractionInput(BaseModel):
    """Aggregated upstream agent outputs for a single customer."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    customer_id: str = Field(..., min_length=1)
    visit_id: Optional[str] = None
    call_session: Optional[CallSession] = None
    detail_result: Optional[DetailAgentResult] = None
    repair_details: Optional[RepairDetails] = None
    knowledge_result: Optional[KnowledgeAgentResult] = None
    appliance_type: Optional[ApplianceType] = None
    requested_slot: Optional[TimeSlot] = None
    human_escalation_required: bool = False
    escalation_reason: Optional[str] = None


class ScheduledAssignment(BaseModel):
    """A single validated technician appointment assignment."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    visit_id: str = Field(..., min_length=1)
    customer_id: str = Field(..., min_length=1)
    technician_id: str = Field(..., min_length=1)
    appointment_date: date
    time_slot: TimeSlot
    appliance_type: ApplianceType
    allocation_status: AllocationStatus
    decision_reason: str = Field(..., min_length=1)
    distance_km: Optional[float] = Field(default=None, ge=0.0)


class TechnicianSchedule(BaseModel):
    """Proposed schedule for a single technician."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    technician_id: str = Field(..., min_length=1)
    technician_name: str = Field(..., min_length=1)
    assignments: list[ScheduledAssignment] = Field(default_factory=list)
    remaining_available_slots: list[TimeSlot] = Field(default_factory=list)


class UnassignedVisit(BaseModel):
    """Booked visit that could not be or was not scheduled."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    visit_id: str = Field(..., min_length=1)
    customer_id: str = Field(..., min_length=1)
    allocation_status: AllocationStatus
    reason: str = Field(..., min_length=1)


class WaitingListOutcome(BaseModel):
    """Outcome for a waiting-list customer processed in FIFO order."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    customer_id: str = Field(..., min_length=1)
    queue_position: int = Field(..., ge=1)
    allocation_status: AllocationStatus
    assigned_technician_id: Optional[str] = None
    assigned_slot: Optional[TimeSlot] = None
    reason: str = Field(..., min_length=1)


class EscalationCase(BaseModel):
    """Case requiring human review or intervention."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    customer_id: str = Field(..., min_length=1)
    visit_id: Optional[str] = None
    reason: str = Field(..., min_length=1)
    source: str = Field(..., min_length=1)


class ScheduleDecision(BaseModel):
    """Complete Level 5 Decision Agent output."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    appointment_date: date
    technician_schedules: dict[str, TechnicianSchedule] = Field(default_factory=dict)
    unassigned_visits: list[UnassignedVisit] = Field(default_factory=list)
    waiting_list_outcomes: list[WaitingListOutcome] = Field(default_factory=list)
    escalations: list[EscalationCase] = Field(default_factory=list)
    validation_passed: bool = True
    validation_errors: list[str] = Field(default_factory=list)
