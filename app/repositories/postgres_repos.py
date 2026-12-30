"""PostgreSQL repository layer using SQLAlchemy 2.x."""

from __future__ import annotations

from datetime import date, datetime, timezone
from typing import Optional
from uuid import uuid4

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.db.postgres_models import (
    CallResponseORM,
    CustomerORM,
    FinalScheduleORM,
    TechnicianORM,
    VisitORM,
    WaitingListORM,
    WaitingListOutreachAttemptORM,
)
from app.schemas.backfill import BackfillAttempt
from app.schemas.call import CallSession
from app.schemas.customer import (
    ContactPreferences,
    Customer,
    Location,
    WaitingListEntry,
    WaitingListStatus,
)
from app.schemas.decision import ScheduleDecision
from app.schemas.technician import Technician, WorkingHours
from app.schemas.visit import ApplianceType, BookingStatus, ConfirmationStatus, TimeSlot, Visit


class DoubleBookingError(ValueError):
    """Raised when a schedule assignment overlaps an existing technician booking."""


def _hhmm_to_minutes(hhmm: str) -> int:
    hour_str, min_str = hhmm.strip().split(":", maxsplit=1)
    return int(hour_str) * 60 + int(min_str)


def _ranges_overlap(start_a: str, end_a: str, start_b: str, end_b: str) -> bool:
    a0, a1 = _hhmm_to_minutes(start_a), _hhmm_to_minutes(end_a)
    b0, b1 = _hhmm_to_minutes(start_b), _hhmm_to_minutes(end_b)
    return a0 < b1 and b0 < a1


class CustomerRepository:
    """Repository for `customers` table operations."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def upsert(self, customer: Customer) -> CustomerORM:
        """Insert or update a customer record idempotently."""
        existing = self.session.get(CustomerORM, customer.customer_id)
        if existing is None:
            record = CustomerORM(
                customer_id=customer.customer_id,
                name=customer.name,
                phone=customer.phone,
                preferred_call_window=customer.contact_preferences.preferred_call_window,
                voice_call_opt_out=customer.contact_preferences.voice_call_opt_out,
                address=customer.location.address,
                latitude=customer.location.latitude,
                longitude=customer.location.longitude,
            )
            self.session.add(record)
            self.session.flush()
            return record

        existing.name = customer.name
        existing.phone = customer.phone
        existing.preferred_call_window = customer.contact_preferences.preferred_call_window
        existing.voice_call_opt_out = customer.contact_preferences.voice_call_opt_out
        existing.address = customer.location.address
        existing.latitude = customer.location.latitude
        existing.longitude = customer.location.longitude
        self.session.flush()
        return existing

    def get(self, customer_id: str) -> Optional[Customer]:
        """Fetch a customer by ID and map to Pydantic Customer."""
        row = self.session.get(CustomerORM, customer_id)
        if row is None:
            return None
        return self._to_schema(row)

    def list_all(self) -> list[Customer]:
        """Return all customers ordered by customer_id."""
        rows = self.session.scalars(
            select(CustomerORM).order_by(CustomerORM.customer_id)
        ).all()
        return [self._to_schema(r) for r in rows]

    def update_opt_out(self, customer_id: str, opt_out: bool) -> bool:
        """Update a customer's voice_call_opt_out flag."""
        row = self.session.get(CustomerORM, customer_id)
        if row is None:
            return False
        row.voice_call_opt_out = opt_out
        return True

    @staticmethod
    def _to_schema(row: CustomerORM) -> Customer:
        return Customer(
            customer_id=row.customer_id,
            name=row.name,
            phone=row.phone,
            location=Location(
                address=row.address,
                latitude=row.latitude,
                longitude=row.longitude,
            ),
            contact_preferences=ContactPreferences(
                preferred_call_window=row.preferred_call_window,
                voice_call_opt_out=row.voice_call_opt_out,
            ),
        )


class TechnicianRepository:
    """Repository for `technicians` table operations."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def upsert(self, technician: Technician) -> TechnicianORM:
        """Insert or update a technician record idempotently."""
        existing = self.session.get(TechnicianORM, technician.technician_id)
        skills = [s.value for s in technician.skills]
        slots = [s.value for s in technician.available_slots]
        wh = technician.working_hours.model_dump(mode="json")

        if existing is None:
            record = TechnicianORM(
                technician_id=technician.technician_id,
                name=technician.name,
                skills=skills,
                base_address=technician.base_location.address,
                base_latitude=technician.base_location.latitude,
                base_longitude=technician.base_location.longitude,
                working_hours=wh,
                available_slots=slots,
            )
            self.session.add(record)
            self.session.flush()
            return record

        existing.name = technician.name
        existing.skills = skills
        existing.base_address = technician.base_location.address
        existing.base_latitude = technician.base_location.latitude
        existing.base_longitude = technician.base_location.longitude
        existing.working_hours = wh
        existing.available_slots = slots
        self.session.flush()
        return existing

    def get(self, technician_id: str) -> Optional[Technician]:
        """Fetch a technician by ID."""
        row = self.session.get(TechnicianORM, technician_id)
        return self._to_schema(row) if row is not None else None

    def list_all(self) -> list[Technician]:
        """Return all technicians ordered by technician_id."""
        rows = self.session.scalars(
            select(TechnicianORM).order_by(TechnicianORM.technician_id)
        ).all()
        return [self._to_schema(r) for r in rows]

    @staticmethod
    def _to_schema(row: TechnicianORM) -> Technician:
        return Technician(
            technician_id=row.technician_id,
            name=row.name,
            base_location=Location(
                address=row.base_address,
                latitude=row.base_latitude,
                longitude=row.base_longitude,
            ),
            skills=[ApplianceType(s) for s in row.skills],
            available_slots=[TimeSlot(s) for s in row.available_slots],
            working_hours=WorkingHours.model_validate(row.working_hours),
        )


class VisitRepository:
    """Repository for `visits` table operations."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def upsert(self, visit: Visit) -> VisitORM:
        """Insert or update a visit record idempotently."""
        existing = self.session.get(VisitORM, visit.visit_id)
        if existing is None:
            record = VisitORM(
                visit_id=visit.visit_id,
                customer_id=visit.customer_id,
                appointment_date=visit.appointment_date,
                preferred_slot=visit.preferred_slot.value,
                appliance_type=visit.appliance_type.value,
                booking_status=visit.booking_status.value,
                confirmation_status=visit.confirmation_status.value,
                assigned_technician_id=visit.technician_id,
                replaces_visit_id=visit.replaces_visit_id,
            )
            self.session.add(record)
            self.session.flush()
            return record

        existing.customer_id = visit.customer_id
        existing.appointment_date = visit.appointment_date
        existing.preferred_slot = visit.preferred_slot.value
        existing.appliance_type = visit.appliance_type.value
        existing.booking_status = visit.booking_status.value
        existing.confirmation_status = visit.confirmation_status.value
        existing.assigned_technician_id = visit.technician_id
        existing.replaces_visit_id = visit.replaces_visit_id
        existing.updated_at = datetime.now(timezone.utc)
        self.session.flush()
        return existing

    def get(self, visit_id: str) -> Optional[Visit]:
        """Fetch a visit by ID."""
        row = self.session.get(VisitORM, visit_id)
        return self._to_schema(row) if row is not None else None

    def list_by_date(self, appointment_date: date) -> list[Visit]:
        """Return all visits for a specific appointment date."""
        rows = self.session.scalars(
            select(VisitORM)
            .where(VisitORM.appointment_date == appointment_date)
            .order_by(VisitORM.visit_id)
        ).all()
        return [self._to_schema(r) for r in rows]

    def update_repair_details(
        self,
        visit_id: str,
        repair_problem: Optional[str],
        address_landmark: Optional[str],
    ) -> bool:
        """Persist extracted repair problem and landmark onto a visit row."""
        row = self.session.get(VisitORM, visit_id)
        if row is None:
            return False
        if repair_problem is not None:
            row.repair_problem = repair_problem
        if address_landmark is not None:
            row.address_landmark = address_landmark
        row.updated_at = datetime.now(timezone.utc)
        return True

    @staticmethod
    def _to_schema(row: VisitORM) -> Visit:
        return Visit(
            visit_id=row.visit_id,
            customer_id=row.customer_id,
            appointment_date=row.appointment_date,
            preferred_slot=TimeSlot(row.preferred_slot),
            technician_id=row.assigned_technician_id,
            appliance_type=ApplianceType(row.appliance_type),
            booking_status=BookingStatus(row.booking_status),
            confirmation_status=ConfirmationStatus(row.confirmation_status),
            replaces_visit_id=row.replaces_visit_id,
        )


class WaitingListRepository:
    """Repository for `waiting_list` table operations."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def upsert(self, entry: WaitingListEntry) -> WaitingListORM:
        """Insert or update a waiting-list entry idempotently."""
        wl_id = f"WL-{entry.customer_id}"
        existing = self.session.get(WaitingListORM, wl_id)
        if existing is None:
            record = WaitingListORM(
                waiting_list_id=wl_id,
                customer_id=entry.customer_id,
                queue_position=entry.queue_position,
                waiting_status=entry.waiting_status.value,
            )
            self.session.add(record)
            self.session.flush()
            return record

        existing.queue_position = entry.queue_position
        existing.waiting_status = entry.waiting_status.value
        self.session.flush()
        return existing

    def update_status(self, customer_id: str, status: WaitingListStatus) -> bool:
        """Update waiting_status for an existing waiting-list customer."""
        row = self.session.scalar(
            select(WaitingListORM).where(WaitingListORM.customer_id == customer_id)
        )
        if row is None:
            return False
        row.waiting_status = status.value
        self.session.flush()
        return True

    def list_fifo(self) -> list[WaitingListEntry]:
        """Return waiting-list entries joined with customer info in FIFO order."""
        stmt = (
            select(WaitingListORM, CustomerORM)
            .join(CustomerORM, CustomerORM.customer_id == WaitingListORM.customer_id)
            .order_by(WaitingListORM.queue_position.asc())
        )
        rows = self.session.execute(stmt).all()
        return [
            WaitingListEntry(
                customer_id=wl.customer_id,
                name=cust.name,
                phone=cust.phone,
                location=Location(
                    address=cust.address,
                    latitude=cust.latitude,
                    longitude=cust.longitude,
                ),
                queue_position=wl.queue_position,
                waiting_status=WaitingListStatus(wl.waiting_status),
            )
            for wl, cust in rows
        ]


class CallResponseRepository:
    """Repository for `call_responses` table operations."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def save_call_session(self, call_session: CallSession) -> CallResponseORM:
        """Persist a Calling Agent outcome row."""
        existing = self.session.scalar(
            select(CallResponseORM).where(CallResponseORM.call_id == call_session.call_id)
        )
        if existing is not None:
            existing.selected_language = (
                call_session.selected_language.value
                if call_session.selected_language
                else None
            )
            existing.customer_response = (
                call_session.customer_choice.value
                if call_session.customer_choice
                else None
            )
            existing.call_status = call_session.call_status.value
            existing.response_timestamp = (
                call_session.ended_at or call_session.started_at or datetime.now(timezone.utc)
            )
            return existing

        record = CallResponseORM(
            call_response_id=f"CR-{uuid4().hex[:10].upper()}",
            customer_id=call_session.customer_id,
            visit_id=call_session.visit_id,
            call_id=call_session.call_id,
            selected_language=(
                call_session.selected_language.value
                if call_session.selected_language
                else None
            ),
            customer_response=(
                call_session.customer_choice.value
                if call_session.customer_choice
                else None
            ),
            call_status=call_session.call_status.value,
            response_timestamp=(
                call_session.ended_at or call_session.started_at or datetime.now(timezone.utc)
            ),
        )
        self.session.add(record)
        return record


class FinalScheduleRepository:
    """Repository for `final_schedule` with overlap & transaction safety."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def save_schedule_decision(
        self, decision: ScheduleDecision
    ) -> list[FinalScheduleORM]:
        """Atomically persist all assignments in a ScheduleDecision.

        Checks for overlapping time ranges per technician/date (using SELECT FOR UPDATE
        on PostgreSQL) so concurrent or conflicting assignments roll back cleanly.
        """
        created: list[FinalScheduleORM] = []
        dialect_name = self.session.bind.dialect.name if self.session.bind else ""

        try:
            for tech_id, tech_schedule in decision.technician_schedules.items():
                stmt = select(FinalScheduleORM).where(
                    FinalScheduleORM.technician_id == tech_id,
                    FinalScheduleORM.appointment_date == decision.appointment_date,
                )
                if dialect_name == "postgresql":
                    stmt = stmt.with_for_update()

                existing_rows = list(self.session.scalars(stmt).all())

                for assignment in tech_schedule.assignments:
                    start_time, end_time = assignment.time_slot.value.split("-", maxsplit=1)
                    fk_visit_id = (
                        None
                        if assignment.visit_id.startswith("WAIT-")
                        else assignment.visit_id
                    )

                    # Idempotent skip if exact same visit/slot was already committed (e.g. backfill)
                    if fk_visit_id is not None and any(
                        r.visit_id == fk_visit_id
                        and r.start_time == start_time
                        and r.end_time == end_time
                        for r in existing_rows
                    ):
                        continue

                    for row in existing_rows:
                        if _ranges_overlap(
                            start_time, end_time, row.start_time, row.end_time
                        ):
                            raise DoubleBookingError(
                                f"Double-booking conflict for technician '{tech_id}' on "
                                f"{decision.appointment_date}: {start_time}-{end_time} "
                                f"overlaps existing {row.start_time}-{row.end_time}."
                            )

                    new_row = FinalScheduleORM(
                        schedule_id=f"SCH-{uuid4().hex[:10].upper()}",
                        visit_id=fk_visit_id,
                        customer_id=assignment.customer_id,
                        technician_id=tech_id,
                        appointment_date=assignment.appointment_date,
                        start_time=start_time,
                        end_time=end_time,
                        allocation_status=assignment.allocation_status.value,
                        decision_reason=assignment.decision_reason,
                    )
                    self.session.add(new_row)
                    existing_rows.append(new_row)
                    created.append(new_row)

            self.session.flush()
            return created
        except IntegrityError as exc:
            self.session.rollback()
            raise DoubleBookingError(
                f"Database constraint rejected schedule persistence: {exc}"
            ) from exc
        except Exception:
            self.session.rollback()
            raise

    def list_by_date(self, appointment_date: date) -> list[FinalScheduleORM]:
        """Return all persisted final_schedule rows for a date."""
        return list(
            self.session.scalars(
                select(FinalScheduleORM)
                .where(FinalScheduleORM.appointment_date == appointment_date)
                .order_by(FinalScheduleORM.technician_id, FinalScheduleORM.start_time)
            ).all()
        )


class BackfillRepository:
    """Repository for idempotent waiting-list outreach and replacement persistence."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def has_replacement_for_visit(self, original_visit_id: str) -> bool:
        """Return True if a replacement visit already exists for original_visit_id."""
        row = self.session.scalar(
            select(VisitORM).where(VisitORM.replaces_visit_id == original_visit_id)
        )
        return row is not None

    def has_contacted_customer_for_visit(
        self, original_visit_id: str, customer_id: str
    ) -> bool:
        """Return True if customer_id was already contacted for original_visit_id."""
        row = self.session.scalar(
            select(WaitingListOutreachAttemptORM).where(
                WaitingListOutreachAttemptORM.original_visit_id == original_visit_id,
                WaitingListOutreachAttemptORM.customer_id == customer_id,
            )
        )
        return row is not None

    def record_attempt(
        self, attempt: BackfillAttempt
    ) -> WaitingListOutreachAttemptORM:
        """Idempotently record a waiting-list outreach attempt."""
        existing = self.session.scalar(
            select(WaitingListOutreachAttemptORM).where(
                WaitingListOutreachAttemptORM.original_visit_id
                == attempt.original_visit_id,
                WaitingListOutreachAttemptORM.customer_id == attempt.customer_id,
            )
        )
        if existing is not None:
            existing.outcome = attempt.outcome
            existing.reason = attempt.reason
            existing.call_id = attempt.call_id
            existing.replacement_visit_id = attempt.replacement_visit_id
            self.session.flush()
            return existing

        row = WaitingListOutreachAttemptORM(
            attempt_id=attempt.attempt_id,
            original_visit_id=attempt.original_visit_id,
            customer_id=attempt.customer_id,
            queue_position=attempt.queue_position,
            call_id=attempt.call_id,
            outcome=attempt.outcome,
            reason=attempt.reason,
            replacement_visit_id=attempt.replacement_visit_id,
            created_at=attempt.timestamp,
        )
        self.session.add(row)
        self.session.flush()
        return row

    def commit_replacement(
        self,
        *,
        replacement_visit: Visit,
        schedule_decision: ScheduleDecision,
        attempt: BackfillAttempt,
    ) -> None:
        """Atomically persist replacement visit, schedule row, waiting status, and attempt."""
        try:
            if replacement_visit.replaces_visit_id:
                stmt = select(VisitORM).where(
                    VisitORM.visit_id == replacement_visit.replaces_visit_id
                )
                if (
                    self.session.bind is not None
                    and self.session.bind.dialect.name == "postgresql"
                ):
                    stmt = stmt.with_for_update()
                self.session.scalar(stmt)
                if self.has_replacement_for_visit(replacement_visit.replaces_visit_id):
                    raise DoubleBookingError(
                        f"Visit '{replacement_visit.replaces_visit_id}' already has a replacement."
                    )
            VisitRepository(self.session).upsert(replacement_visit)
            FinalScheduleRepository(self.session).save_schedule_decision(
                schedule_decision
            )
            WaitingListRepository(self.session).update_status(
                replacement_visit.customer_id, WaitingListStatus.SCHEDULED
            )
            self.record_attempt(attempt)
            self.session.flush()
        except IntegrityError as exc:
            self.session.rollback()
            raise DoubleBookingError(
                f"Concurrent or duplicate backfill replacement rejected: {exc}"
            ) from exc
        except Exception:
            self.session.rollback()
            raise
