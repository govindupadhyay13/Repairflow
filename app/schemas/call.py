"""Call session and structured call-log Pydantic schemas."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.customer import Language
from app.schemas.state import CallStatus, CustomerChoice


class CallEventType(str, Enum):
    """Structured event types emitted during an IVR call session."""

    CALL_BLOCKED = "call_blocked"
    CALL_RINGING = "call_ringing"
    CALL_NO_ANSWER = "call_no_answer"
    GREETING_PLAYED = "greeting_played"
    LANGUAGE_SELECTED = "language_selected"
    INVALID_LANGUAGE_KEY = "invalid_language_key"
    APPOINTMENT_PROMPTED = "appointment_prompted"
    APPOINTMENT_CONFIRMED = "appointment_confirmed"
    APPOINTMENT_CANCELLED = "appointment_cancelled"
    RESCHEDULE_REQUESTED = "reschedule_requested"
    INVALID_APPOINTMENT_KEY = "invalid_appointment_key"
    MAX_INVALID_ATTEMPTS = "max_invalid_attempts"
    OPT_OUT_REQUESTED = "opt_out_requested"
    CALL_ENDED = "call_ended"


class CallLogEntry(BaseModel):
    """Single structured interaction event within a call session."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    call_id: str = Field(..., min_length=1)
    customer_id: str = Field(..., min_length=1)
    visit_id: str = Field(..., min_length=1)
    timestamp: datetime
    event_type: CallEventType
    customer_input: Optional[str] = None
    system_response: Optional[str] = None
    selected_language: Optional[Language] = None
    call_status: CallStatus


class CallSession(BaseModel):
    """Tracks the full lifecycle of a single outbound IVR call."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    call_id: str = Field(..., min_length=1, description="Unique call session ID.")
    customer_id: str = Field(..., min_length=1, description="Target customer ID.")
    visit_id: str = Field(..., min_length=1, description="Associated visit ID.")
    selected_language: Optional[Language] = Field(
        default=None, description="Language chosen via IVR for this call only."
    )
    call_status: CallStatus = Field(
        default=CallStatus.NOT_STARTED, description="Current/final call status."
    )
    customer_choice: Optional[CustomerChoice] = Field(
        default=None, description="Appointment decision or opt-out choice."
    )
    invalid_attempts: int = Field(
        default=0, ge=0, description="Number of invalid key presses recorded."
    )
    started_at: Optional[datetime] = Field(
        default=None, description="Timestamp when the call was initiated."
    )
    ended_at: Optional[datetime] = Field(
        default=None, description="Timestamp when the call terminated."
    )
    conversation_history: list[CallLogEntry] = Field(
        default_factory=list, description="Ordered list of structured call events."
    )
    failure_reason: Optional[str] = Field(
        default=None, description="Reason if call was skipped, unanswered, or failed."
    )
