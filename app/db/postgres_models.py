"""SQLAlchemy 2.x ORM models for RepairFlow AI PostgreSQL persistence."""

from __future__ import annotations

from datetime import date, datetime, timezone
from typing import Any, Optional

from sqlalchemy import (
    JSON,
    Boolean,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    """Declarative base for all PostgreSQL ORM tables."""


class CustomerORM(Base):
    """PostgreSQL `customers` table."""

    __tablename__ = "customers"

    customer_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    phone: Mapped[str] = mapped_column(String(20), nullable=False)
    preferred_call_window: Mapped[Optional[str]] = mapped_column(
        String(32), nullable=True
    )
    voice_call_opt_out: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False
    )
    address: Mapped[str] = mapped_column(String(500), nullable=False)
    latitude: Mapped[float] = mapped_column(Float, nullable=False)
    longitude: Mapped[float] = mapped_column(Float, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now
    )


class TechnicianORM(Base):
    """PostgreSQL `technicians` table."""

    __tablename__ = "technicians"

    technician_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    skills: Mapped[list[str]] = mapped_column(JSON, nullable=False)
    base_address: Mapped[str] = mapped_column(String(500), nullable=False)
    base_latitude: Mapped[float] = mapped_column(Float, nullable=False)
    base_longitude: Mapped[float] = mapped_column(Float, nullable=False)
    working_hours: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    available_slots: Mapped[list[str]] = mapped_column(JSON, nullable=False)


class VisitORM(Base):
    """PostgreSQL `visits` table preserving original booking information."""

    __tablename__ = "visits"

    visit_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    customer_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("customers.customer_id", ondelete="RESTRICT"),
        nullable=False,
    )
    appointment_date: Mapped[date] = mapped_column(Date, nullable=False)
    preferred_slot: Mapped[str] = mapped_column(String(32), nullable=False)
    appliance_type: Mapped[str] = mapped_column(String(64), nullable=False)
    repair_problem: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    address_landmark: Mapped[Optional[str]] = mapped_column(String(300), nullable=True)
    booking_status: Mapped[str] = mapped_column(String(32), nullable=False)
    confirmation_status: Mapped[str] = mapped_column(String(32), nullable=False)
    assigned_technician_id: Mapped[Optional[str]] = mapped_column(
        String(64),
        ForeignKey("technicians.technician_id", ondelete="SET NULL"),
        nullable=True,
    )
    replaces_visit_id: Mapped[Optional[str]] = mapped_column(
        String(64),
        ForeignKey("visits.visit_id", ondelete="SET NULL"),
        nullable=True,
        unique=True,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now, onupdate=_utc_now
    )


class WaitingListORM(Base):
    """PostgreSQL `waiting_list` table with FIFO queue uniqueness."""

    __tablename__ = "waiting_list"

    waiting_list_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    customer_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("customers.customer_id", ondelete="CASCADE"),
        nullable=False,
        unique=True,
    )
    queue_position: Mapped[int] = mapped_column(Integer, nullable=False, unique=True)
    waiting_status: Mapped[str] = mapped_column(String(32), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now
    )


class WaitingListOutreachAttemptORM(Base):
    """PostgreSQL `waiting_list_outreach_attempts` table for idempotent backfill."""

    __tablename__ = "waiting_list_outreach_attempts"
    __table_args__ = (
        UniqueConstraint(
            "original_visit_id",
            "customer_id",
            name="uq_outreach_visit_customer",
        ),
    )

    attempt_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    original_visit_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("visits.visit_id", ondelete="CASCADE"),
        nullable=False,
    )
    customer_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("customers.customer_id", ondelete="CASCADE"),
        nullable=False,
    )
    queue_position: Mapped[int] = mapped_column(Integer, nullable=False)
    call_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    outcome: Mapped[str] = mapped_column(String(64), nullable=False)
    reason: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    replacement_visit_id: Mapped[Optional[str]] = mapped_column(
        String(64),
        ForeignKey("visits.visit_id", ondelete="SET NULL"),
        nullable=True,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now
    )


class CallResponseORM(Base):
    """PostgreSQL `call_responses` table for Calling Agent outcomes."""

    __tablename__ = "call_responses"

    call_response_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    customer_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("customers.customer_id", ondelete="CASCADE"),
        nullable=False,
    )
    visit_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("visits.visit_id", ondelete="CASCADE"),
        nullable=False,
    )
    call_id: Mapped[str] = mapped_column(String(64), nullable=False, unique=True)
    selected_language: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    customer_response: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    call_status: Mapped[str] = mapped_column(String(64), nullable=False)
    response_timestamp: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now
    )


class FinalScheduleORM(Base):
    """PostgreSQL `final_schedule` table with technician/slot uniqueness."""

    __tablename__ = "final_schedule"
    __table_args__ = (
        UniqueConstraint(
            "technician_id",
            "appointment_date",
            "start_time",
            "end_time",
            name="uq_final_schedule_tech_date_slot",
        ),
    )

    schedule_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    visit_id: Mapped[Optional[str]] = mapped_column(
        String(64),
        ForeignKey("visits.visit_id", ondelete="SET NULL"),
        nullable=True,
        unique=True,
    )
    customer_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("customers.customer_id", ondelete="RESTRICT"),
        nullable=False,
    )
    technician_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("technicians.technician_id", ondelete="RESTRICT"),
        nullable=False,
    )
    appointment_date: Mapped[date] = mapped_column(Date, nullable=False)
    start_time: Mapped[str] = mapped_column(String(5), nullable=False)
    end_time: Mapped[str] = mapped_column(String(5), nullable=False)
    allocation_status: Mapped[str] = mapped_column(String(32), nullable=False)
    decision_reason: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_utc_now
    )
