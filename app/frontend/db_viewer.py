"""Live PostgreSQL and MongoDB data fetcher for the Streamlit Database & Execution Logs view."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from sqlalchemy import select, text

from app.config import settings
from app.db.mongo import create_mongo_client, get_mongo_database
from app.db.postgres import create_db_engine, create_session_factory
from app.db.postgres_models import (
    CallResponseORM,
    CustomerORM,
    FinalScheduleORM,
    TechnicianORM,
    VisitORM,
    WaitingListORM,
    WaitingListOutreachAttemptORM,
)


@dataclass
class DatabaseSnapshot:
    """Actual persisted PostgreSQL and MongoDB records for UI display."""

    postgres_connected: bool = False
    mongo_connected: bool = False
    postgres_error: Optional[str] = None
    mongo_error: Optional[str] = None
    customers: list[dict[str, Any]] = field(default_factory=list)
    technicians: list[dict[str, Any]] = field(default_factory=list)
    visits: list[dict[str, Any]] = field(default_factory=list)
    waiting_list: list[dict[str, Any]] = field(default_factory=list)
    call_responses: list[dict[str, Any]] = field(default_factory=list)
    final_schedule: list[dict[str, Any]] = field(default_factory=list)
    outreach_attempts: list[dict[str, Any]] = field(default_factory=list)
    call_transcripts: list[dict[str, Any]] = field(default_factory=list)
    extracted_details: list[dict[str, Any]] = field(default_factory=list)
    agent_decision_logs: list[dict[str, Any]] = field(default_factory=list)
    human_escalations: list[dict[str, Any]] = field(default_factory=list)


def _clean_mongo_doc(doc: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in doc.items():
        if k == "_id":
            continue
        out[k] = str(v) if not isinstance(v, (str, int, float, bool, list, dict, type(None))) else v
    return out


def fetch_database_snapshot(
    *,
    customer_filter: Optional[str] = None,
    postgres_url: Optional[str] = None,
    mongodb_uri: Optional[str] = None,
    mongodb_db_name: Optional[str] = None,
) -> DatabaseSnapshot:
    """Query live PostgreSQL and MongoDB records without hardcoding any rows."""
    snap = DatabaseSnapshot()
    cust_id = customer_filter.strip() if customer_filter and customer_filter.strip() not in ("", "All") else None

    engine = None
    try:
        engine = create_db_engine(postgres_url or settings.postgres_url)
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        factory = create_session_factory(engine)
        with factory() as session:
            c_stmt = select(CustomerORM).order_by(CustomerORM.customer_id)
            if cust_id:
                c_stmt = c_stmt.where(CustomerORM.customer_id == cust_id)
            snap.customers = [
                {
                    "customer_id": r.customer_id,
                    "name": r.name,
                    "phone": r.phone,
                    "call_window": r.preferred_call_window,
                    "opt_out": r.voice_call_opt_out,
                    "address": r.address,
                }
                for r in session.scalars(c_stmt).all()
            ]

            snap.technicians = [
                {
                    "technician_id": r.technician_id,
                    "name": r.name,
                    "skills": ", ".join(r.skills),
                    "available_slots": ", ".join(r.available_slots),
                    "address": r.base_address,
                }
                for r in session.scalars(select(TechnicianORM).order_by(TechnicianORM.technician_id)).all()
            ]

            v_stmt = select(VisitORM).order_by(VisitORM.visit_id)
            if cust_id:
                v_stmt = v_stmt.where(VisitORM.customer_id == cust_id)
            snap.visits = [
                {
                    "visit_id": r.visit_id,
                    "customer_id": r.customer_id,
                    "date": str(r.appointment_date),
                    "slot": r.preferred_slot,
                    "appliance": r.appliance_type,
                    "booking_status": r.booking_status,
                    "confirmation_status": r.confirmation_status,
                    "assigned_technician_id": r.assigned_technician_id,
                    "replaces_visit_id": r.replaces_visit_id,
                }
                for r in session.scalars(v_stmt).all()
            ]

            w_stmt = select(WaitingListORM).order_by(WaitingListORM.queue_position)
            if cust_id:
                w_stmt = w_stmt.where(WaitingListORM.customer_id == cust_id)
            snap.waiting_list = [
                {
                    "queue_position": r.queue_position,
                    "customer_id": r.customer_id,
                    "waiting_status": r.waiting_status,
                    "waiting_list_id": r.waiting_list_id,
                }
                for r in session.scalars(w_stmt).all()
            ]

            cr_stmt = select(CallResponseORM).order_by(CallResponseORM.call_id)
            if cust_id:
                cr_stmt = cr_stmt.where(CallResponseORM.customer_id == cust_id)
            snap.call_responses = [
                {
                    "call_id": r.call_id,
                    "customer_id": r.customer_id,
                    "visit_id": r.visit_id,
                    "language": r.selected_language,
                    "response": r.customer_response,
                    "call_status": r.call_status,
                }
                for r in session.scalars(cr_stmt).all()
            ]

            fs_stmt = select(FinalScheduleORM).order_by(
                FinalScheduleORM.appointment_date,
                FinalScheduleORM.technician_id,
                FinalScheduleORM.start_time,
            )
            if cust_id:
                fs_stmt = fs_stmt.where(FinalScheduleORM.customer_id == cust_id)
            snap.final_schedule = [
                {
                    "schedule_id": r.schedule_id,
                    "technician_id": r.technician_id,
                    "customer_id": r.customer_id,
                    "visit_id": r.visit_id,
                    "date": str(r.appointment_date),
                    "time": f"{r.start_time}-{r.end_time}",
                    "status": r.allocation_status,
                    "reason": r.decision_reason,
                }
                for r in session.scalars(fs_stmt).all()
            ]

            oa_stmt = select(WaitingListOutreachAttemptORM).order_by(
                WaitingListOutreachAttemptORM.queue_position
            )
            if cust_id:
                oa_stmt = oa_stmt.where(WaitingListOutreachAttemptORM.customer_id == cust_id)
            snap.outreach_attempts = [
                {
                    "attempt_id": r.attempt_id,
                    "original_visit_id": r.original_visit_id,
                    "customer_id": r.customer_id,
                    "call_id": r.call_id,
                    "outcome": r.outcome,
                    "replacement_visit_id": r.replacement_visit_id,
                    "reason": r.reason,
                }
                for r in session.scalars(oa_stmt).all()
            ]
        snap.postgres_connected = True
    except Exception as exc:
        snap.postgres_error = str(exc)
    finally:
        if engine is not None:
            engine.dispose()

    client = None
    try:
        client = create_mongo_client(mongodb_uri or settings.mongodb_uri)
        client.admin.command("ping")
        db = get_mongo_database(client, mongodb_db_name or settings.mongodb_db_name)
        q = {"customer_id": cust_id} if cust_id else {}
        snap.call_transcripts = [
            _clean_mongo_doc(d) for d in db["call_transcripts"].find(q).sort("call_id", 1)
        ]
        snap.extracted_details = [
            _clean_mongo_doc(d) for d in db["extracted_details"].find(q).sort("call_id", 1)
        ]
        snap.agent_decision_logs = [
            _clean_mongo_doc(d) for d in db["agent_decision_logs"].find(q).sort("decision_id", 1)
        ]
        snap.human_escalations = [
            _clean_mongo_doc(d) for d in db["human_escalations"].find(q).sort("escalation_id", 1)
        ]
        snap.mongo_connected = True
    except Exception as exc:
        snap.mongo_error = str(exc)
    finally:
        if client is not None:
            client.close()

    return snap
