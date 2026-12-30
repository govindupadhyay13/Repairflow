"""Pydantic schemas for automated FIFO waiting-list backfill."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.visit import TimeSlot, Visit


class BackfillOutcomeStatus(str, Enum):
    """Terminal or intermediate outcome of the waiting-list backfill workflow."""

    REPLACEMENT_SCHEDULED = "replacement_scheduled"
    WAITING_LIST_EXHAUSTED = "waiting_list_exhausted"
    PENDING_DETAILS = "pending_details"
    HUMAN_ESCALATION = "human_escalation"
    BACKFILL_FAILED = "backfill_failed"


class BackfillAttempt(BaseModel):
    """Tracks a single outreach attempt to a waiting-list customer."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    attempt_id: str = Field(..., min_length=1)
    original_visit_id: str = Field(..., min_length=1)
    customer_id: str = Field(..., min_length=1)
    queue_position: int = Field(..., ge=1)
    call_id: Optional[str] = None
    outcome: str = Field(..., min_length=1)
    reason: Optional[str] = None
    replacement_visit_id: Optional[str] = None
    timestamp: datetime


class BackfillResult(BaseModel):
    """Structured result returned by the waiting-list backfill workflow."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    original_visit_id: str = Field(..., min_length=1)
    status: BackfillOutcomeStatus
    replacement_visit: Optional[Visit] = None
    assigned_technician_id: Optional[str] = None
    assigned_slot: Optional[TimeSlot] = None
    attempts: list[BackfillAttempt] = Field(default_factory=list)
    reason: str = Field(..., min_length=1)
