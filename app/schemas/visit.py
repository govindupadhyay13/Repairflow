"""Visit and appointment Pydantic schemas."""

from __future__ import annotations

from datetime import date
from enum import Enum
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


class ApplianceType(str, Enum):
    """Supported home appliance categories."""

    REFRIGERATOR = "refrigerator"
    WASHING_MACHINE = "washing_machine"
    AIR_CONDITIONER = "air_conditioner"
    MICROWAVE = "microwave"
    DISHWASHER = "dishwasher"
    WATER_PURIFIER = "water_purifier"
    TELEVISION = "television"


class TimeSlot(str, Enum):
    """Standardized service appointment time slots."""

    MORNING_EARLY = "09:00-11:00"
    MORNING_LATE = "11:00-13:00"
    MIDDAY = "13:00-15:00"
    AFTERNOON = "14:00-16:00"
    EVENING_EARLY = "16:00-18:00"
    EVENING_LATE = "18:00-20:00"


class BookingStatus(str, Enum):
    """Lifecycle status of a scheduled repair visit."""

    SCHEDULED = "scheduled"
    CONFIRMED = "confirmed"
    RESCHEDULED = "rescheduled"
    CANCELLED = "cancelled"
    COMPLETED = "completed"
    NO_SHOW = "no_show"


class ConfirmationStatus(str, Enum):
    """Customer confirmation state for an upcoming visit."""

    PENDING = "pending"
    CONFIRMED = "confirmed"
    DECLINED = "declined"
    UNREACHABLE = "unreachable"
    RESCHEDULE_REQUESTED = "reschedule_requested"


class Visit(BaseModel):
    """Represents a scheduled appliance repair appointment."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    visit_id: str = Field(..., min_length=1, description="Unique visit identifier.")
    customer_id: str = Field(..., min_length=1, description="Referenced customer ID.")
    appointment_date: date = Field(..., description="Scheduled date of the visit.")
    preferred_slot: TimeSlot = Field(..., description="Booked service time window.")
    technician_id: Optional[str] = Field(
        default=None, min_length=1, description="Assigned technician ID, if assigned."
    )
    appliance_type: ApplianceType = Field(..., description="Appliance to be serviced.")
    booking_status: BookingStatus = Field(..., description="Current booking status.")
    confirmation_status: ConfirmationStatus = Field(
        ..., description="Customer confirmation status."
    )
    replaces_visit_id: Optional[str] = Field(
        default=None,
        min_length=1,
        description="Original vacant visit ID replaced by this appointment.",
    )
