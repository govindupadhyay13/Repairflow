"""Customer and waiting-list Pydantic schemas."""

from __future__ import annotations

import re
from datetime import time
from enum import Enum
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

INDIAN_PHONE_PATTERN = re.compile(r"^\+91[6-9]\d{9}$")
CALL_WINDOW_PATTERN = re.compile(r"^\d{2}:\d{2}-\d{2}:\d{2}$")


class Language(str, Enum):
    """Supported customer communication languages."""

    ENGLISH = "English"
    HINDI = "Hindi"
    HINGLISH = "Hinglish"
    TAMIL = "Tamil"
    TELUGU = "Telugu"
    KANNADA = "Kannada"
    MARATHI = "Marathi"
    BENGALI = "Bengali"


class PriorityLevel(str, Enum):
    """Urgency or priority level for repairs and waiting-list entries."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    URGENT = "urgent"


class WaitingListStatus(str, Enum):
    """Status of a customer on the repair waiting list."""

    WAITING = "waiting"
    NOTIFIED = "notified"
    SCHEDULED = "scheduled"
    CANCELLED = "cancelled"
    EXPIRED = "expired"


class ContactPreferences(BaseModel):
    """Voice-only customer communication preferences from the booking application."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    preferred_call_window: Optional[str] = Field(
        default=None,
        description="Optional preferred calling time window in HH:MM-HH:MM format.",
    )
    voice_call_opt_out: bool = Field(
        default=False,
        description="Whether the customer has opted out of automated voice calls.",
    )

    @field_validator("preferred_call_window")
    @classmethod
    def validate_call_window(cls, value: Optional[str]) -> Optional[str]:
        """Ensure preferred_call_window is a valid HH:MM-HH:MM time range."""
        if value is None:
            return None
        cleaned = value.strip()
        if not CALL_WINDOW_PATTERN.match(cleaned):
            raise ValueError(
                f"Invalid preferred_call_window '{value}'. Expected HH:MM-HH:MM."
            )
        start_str, end_str = cleaned.split("-", maxsplit=1)
        try:
            time.fromisoformat(start_str)
            time.fromisoformat(end_str)
        except ValueError as exc:
            raise ValueError(
                f"Invalid time values in preferred_call_window '{value}'."
            ) from exc
        return cleaned


def _validate_indian_phone(value: str) -> str:
    """Validate that a phone number follows the +91XXXXXXXXXX Indian format."""
    cleaned = value.strip()
    if not INDIAN_PHONE_PATTERN.match(cleaned):
        raise ValueError(
            f"Invalid Indian phone number '{value}'. Expected format +91XXXXXXXXXX."
        )
    return cleaned


class Location(BaseModel):
    """Structured geographical location with coordinates."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    address: str = Field(..., min_length=1, description="Street or locality address.")
    latitude: float = Field(
        ..., ge=-90.0, le=90.0, description="Latitude in decimal degrees [-90, 90]."
    )
    longitude: float = Field(
        ...,
        ge=-180.0,
        le=180.0,
        description="Longitude in decimal degrees [-180, 180].",
    )


class Customer(BaseModel):
    """Represents a customer record."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    customer_id: str = Field(..., min_length=1, description="Unique customer ID.")
    name: str = Field(..., min_length=1, description="Full name of the customer.")
    phone: str = Field(..., description="Indian mobile number in +91XXXXXXXXXX format.")
    location: Location = Field(..., description="Customer service location.")
    contact_preferences: ContactPreferences = Field(
        default_factory=ContactPreferences,
        description="Channel, calling window, and voice opt-out preferences.",
    )

    @field_validator("phone")
    @classmethod
    def validate_phone(cls, value: str) -> str:
        """Ensure phone matches standard Indian mobile format."""
        return _validate_indian_phone(value)


class WaitingListEntry(BaseModel):
    """Represents a customer in the FIFO repair waiting list."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    customer_id: str = Field(..., min_length=1, description="Waiting customer ID.")
    name: str = Field(..., min_length=1, description="Customer full name.")
    phone: str = Field(..., description="Indian mobile number in +91XXXXXXXXXX format.")
    location: Location = Field(..., description="Customer service location.")
    queue_position: int = Field(
        ..., ge=1, description="1-based FIFO position in the waiting queue."
    )
    waiting_status: WaitingListStatus = Field(
        ..., description="Current waiting-list status."
    )

    @field_validator("phone")
    @classmethod
    def validate_phone(cls, value: str) -> str:
        """Ensure phone matches standard Indian mobile format."""
        return _validate_indian_phone(value)
