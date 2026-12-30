"""Pydantic data models and shared state schemas for RepairFlow AI."""

from app.schemas.backfill import (
    BackfillAttempt,
    BackfillOutcomeStatus,
    BackfillResult,
)
from app.schemas.call import CallEventType, CallLogEntry, CallSession
from app.schemas.customer import (
    ContactPreferences,
    Customer,
    Language,
    Location,
    PriorityLevel,
    WaitingListEntry,
    WaitingListStatus,
)
from app.schemas.decision import (
    AllocationStatus,
    CustomerInteractionInput,
    EscalationCase,
    ScheduleDecision,
    ScheduledAssignment,
    TechnicianSchedule,
    UnassignedVisit,
    WaitingListOutcome,
)
from app.schemas.details import DetailAgentResult, RepairDetails
from app.schemas.graph_state import (
    HumanDecision,
    HumanDecisionAction,
    RepairGraphState,
)
from app.schemas.knowledge import (
    KnowledgeAgentAnswer,
    KnowledgeAgentResult,
    RetrievedChunk,
)
from app.schemas.state import (
    CallStatus,
    ConversationTurn,
    CustomerChoice,
    ExtractedDetails,
    FinalDecision,
    RepairState,
)
from app.schemas.technician import Technician, Weekday, WorkingHours
from app.schemas.visit import (
    ApplianceType,
    BookingStatus,
    ConfirmationStatus,
    TimeSlot,
    Visit,
)

__all__ = [
    "AllocationStatus",
    "ApplianceType",
    "BackfillAttempt",
    "BackfillOutcomeStatus",
    "BackfillResult",
    "BookingStatus",
    "CallEventType",
    "CallLogEntry",
    "CallSession",
    "CallStatus",
    "ConfirmationStatus",
    "ContactPreferences",
    "ConversationTurn",
    "Customer",
    "CustomerChoice",
    "CustomerInteractionInput",
    "DetailAgentResult",
    "EscalationCase",
    "ExtractedDetails",
    "FinalDecision",
    "HumanDecision",
    "HumanDecisionAction",
    "KnowledgeAgentAnswer",
    "KnowledgeAgentResult",
    "Language",
    "Location",
    "PriorityLevel",
    "RepairDetails",
    "RepairGraphState",
    "RepairState",
    "RetrievedChunk",
    "ScheduleDecision",
    "ScheduledAssignment",
    "Technician",
    "TechnicianSchedule",
    "TimeSlot",
    "UnassignedVisit",
    "Visit",
    "WaitingListEntry",
    "WaitingListOutcome",
    "WaitingListStatus",
    "Weekday",
    "WorkingHours",
]
