"""Technician Pydantic schemas."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.customer import Location
from app.schemas.visit import ApplianceType, TimeSlot


class Weekday(str, Enum):
    """Days of the week for technician schedules."""

    MON = "Mon"
    TUE = "Tue"
    WED = "Wed"
    THU = "Thu"
    FRI = "Fri"
    SAT = "Sat"
    SUN = "Sun"


class WorkingHours(BaseModel):
    """Technician daily working hours and active days."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    start_time: str = Field(
        ..., pattern=r"^\d{2}:\d{2}$", description="Shift start in HH:MM (24h)."
    )
    end_time: str = Field(
        ..., pattern=r"^\d{2}:\d{2}$", description="Shift end in HH:MM (24h)."
    )
    working_days: list[Weekday] = Field(
        ..., min_length=1, description="Days the technician is available."
    )


class Technician(BaseModel):
    """Represents a field repair technician."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    technician_id: str = Field(..., min_length=1, description="Unique technician ID.")
    name: str = Field(..., min_length=1, description="Technician full name.")
    base_location: Location = Field(
        ..., description="Technician base location with coordinates."
    )
    skills: list[ApplianceType] = Field(
        ..., min_length=1, description="Appliance types the technician can service."
    )
    available_slots: list[TimeSlot] = Field(
        default_factory=list, description="Currently open time slots."
    )
    working_hours: WorkingHours = Field(..., description="Technician shift schedule.")
