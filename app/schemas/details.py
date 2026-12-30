"""Structured repair-detail extraction schemas for Level 3 Detail Agent."""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.schemas.state import CustomerChoice, RepairState
from app.schemas.visit import ApplianceType

REQUIRED_DETAIL_FIELDS: tuple[str, ...] = (
    "appliance_problem",
    "address_landmark",
    "preferred_time_slot",
)


class RepairDetails(BaseModel):
    """Structured repair details extracted from natural-language customer input."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    appliance_type: Optional[ApplianceType] = Field(
        default=None,
        description="Normalized appliance category when collected during intake.",
    )
    appliance_problem: Optional[str] = Field(
        default=None,
        description="Appliance type and malfunction described by the customer.",
    )
    address_landmark: Optional[str] = Field(
        default=None,
        description="Nearby landmark or address clarification provided by the customer.",
    )
    preferred_time_slot: Optional[str] = Field(
        default=None,
        description="Specific preferred appointment time slot or window.",
    )
    needs_clarification: bool = Field(
        default=False,
        description="True when required details are missing, ambiguous, or revised.",
    )
    missing_fields: list[str] = Field(
        default_factory=list,
        description="List of missing or ambiguous required fields.",
    )
    clarification_reason: Optional[str] = Field(
        default=None,
        description="Explanation of what needs clarification from the customer.",
    )
    intent_revision: Optional[CustomerChoice] = Field(
        default=None,
        description=(
            "Set when the customer revises an earlier choice "
            "(e.g., changing from confirm to reschedule)."
        ),
    )
    revision_reason: Optional[str] = Field(
        default=None,
        description="Reason for the customer's intent revision, if any.",
    )
    available_on_appointment_date: Optional[bool] = Field(
        default=None,
        description="Whether the customer confirmed availability on the appointment date.",
    )

    @model_validator(mode="after")
    def sync_missing_fields_and_clarification(self) -> "RepairDetails":
        """Normalize empty strings to None and keep missing_fields consistent."""
        for field_name in REQUIRED_DETAIL_FIELDS:
            val = getattr(self, field_name)
            if isinstance(val, str) and not val.strip():
                setattr(self, field_name, None)

        computed_missing = [
            field_name
            for field_name in REQUIRED_DETAIL_FIELDS
            if getattr(self, field_name) is None
        ]
        # Preserve any additional ambiguous field flags while ensuring required ones exist
        merged_missing = list(dict.fromkeys([*computed_missing, *self.missing_fields]))
        # Remove any field that is actually populated unless explicitly flagged as ambiguous
        self.missing_fields = [
            f
            for f in merged_missing
            if getattr(self, f, None) is None or self.needs_clarification
        ]
        if computed_missing:
            self.needs_clarification = True
        return self


class DetailAgentResult(BaseModel):
    """Output returned by the Detail Agent after processing a customer turn."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    state: RepairState
    repair_details: RepairDetails
    follow_up_question: Optional[str] = None
    is_complete: bool = False
    intent_revised: bool = False
    error: Optional[str] = None
