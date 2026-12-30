"""Live PostgreSQL integration tests (skipped unless REPAIRFLOW_TEST_POSTGRES_URL is set)."""

from __future__ import annotations

import os
from datetime import date

import pytest

TEST_PG_URL = os.getenv("REPAIRFLOW_TEST_POSTGRES_URL", "").strip()


def _is_isolated_test_pg_url(url: str) -> bool:
    if not url:
        return False
    from sqlalchemy.engine.url import make_url

    db_name = (make_url(url).database or "").lower()
    return "test" in db_name and db_name not in {"repairflow", "postgres"}


pytestmark = [
    pytest.mark.live_postgres,
    pytest.mark.skipif(
        not _is_isolated_test_pg_url(TEST_PG_URL),
        reason=(
            "REPAIRFLOW_TEST_POSTGRES_URL must point to an isolated test database "
            "(name containing 'test', e.g. repairflow_test); skipping destructive live PostgreSQL tests."
        ),
    ),
]


def test_live_postgres_migrations_seed_and_exclusion_constraint() -> None:
    """Verify real PostgreSQL connection, seeding, and btree_gist overlap constraint."""
    from alembic import command
    from alembic.config import Config
    from sqlalchemy import text

    from app.db import create_db_engine, create_session_factory, seed_database
    from app.repositories import DoubleBookingError, FinalScheduleRepository
    from app.schemas import (
        AllocationStatus,
        ApplianceType,
        ScheduleDecision,
        ScheduledAssignment,
        TechnicianSchedule,
        TimeSlot,
    )

    alembic_cfg = Config("alembic.ini")
    alembic_cfg.set_main_option("sqlalchemy.url", TEST_PG_URL)
    command.upgrade(alembic_cfg, "head")

    engine = create_db_engine(TEST_PG_URL)
    factory = create_session_factory(engine)
    target_date = date(2026, 12, 31)

    with factory() as session:
        session.execute(text("DELETE FROM final_schedule"))
        session.execute(text("DELETE FROM call_responses"))
        session.commit()
        summary = seed_database(session, service_date=date(2026, 12, 30))
        assert summary.visits_seeded == 10

        overlapping = ScheduleDecision(
            appointment_date=target_date,
            technician_schedules={
                "TECH-001": TechnicianSchedule(
                    technician_id="TECH-001",
                    technician_name="Rajesh Kumar",
                    assignments=[
                        ScheduledAssignment(
                            visit_id="VIS-001",
                            customer_id="CUST-001",
                            technician_id="TECH-001",
                            appointment_date=target_date,
                            time_slot=TimeSlot.MIDDAY,
                            appliance_type=ApplianceType.AIR_CONDITIONER,
                            allocation_status=AllocationStatus.SCHEDULED,
                            decision_reason="First",
                        ),
                        ScheduledAssignment(
                            visit_id="VIS-003",
                            customer_id="CUST-003",
                            technician_id="TECH-001",
                            appointment_date=target_date,
                            time_slot=TimeSlot.AFTERNOON,
                            appliance_type=ApplianceType.REFRIGERATOR,
                            allocation_status=AllocationStatus.SCHEDULED,
                            decision_reason="Overlaps MIDDAY",
                        ),
                    ],
                )
            },
        )
        with pytest.raises(DoubleBookingError):
            FinalScheduleRepository(session).save_schedule_decision(overlapping)


def test_live_postgres_concurrent_backfill_advisory_lock() -> None:
    """Verify two independent PostgreSQL connections cannot concurrently backfill the same visit."""
    import threading
    import time
    from datetime import datetime
    from zoneinfo import ZoneInfo

    from sqlalchemy import select, text

    from app.agents.decision_agent import DecisionAgent
    from app.agents.detail_agent import DetailAgent
    from app.db import (
        WaitingListOutreachAttemptORM,
        VisitORM,
        create_db_engine,
        create_session_factory,
        seed_database,
    )
    from app.orchestration.backfill import WaitingListBackfillCoordinator
    from app.repositories import (
        CustomerRepository,
        FinalScheduleRepository,
        TechnicianRepository,
        VisitRepository,
        WaitingListRepository,
    )
    from app.schemas import (
        ApplianceType,
        BackfillOutcomeStatus,
        RepairDetails,
    )
    from app.services import PersistenceService

    class _NoopMongoCol:
        def insert_one(self, doc):  # type: ignore[no-untyped-def]
            return None

        def replace_one(self, filter_doc, replacement, upsert=False):  # type: ignore[no-untyped-def]
            return None

    class _NoopMongoDB:
        def __getitem__(self, name: str) -> _NoopMongoCol:
            return _NoopMongoCol()

    class _SlowExtractor:
        def extract(self, **kwargs):  # type: ignore[no-untyped-def]
            time.sleep(0.25)
            return RepairDetails(
                appliance_type=ApplianceType.AIR_CONDITIONER,
                appliance_problem="AC not cooling",
                address_landmark="Near Temple",
                preferred_time_slot="11:00-13:00",
                available_on_appointment_date=True,
            )

    engine1 = create_db_engine(TEST_PG_URL)
    engine2 = create_db_engine(TEST_PG_URL)
    factory1 = create_session_factory(engine1)
    factory2 = create_session_factory(engine2)

    try:
        with factory1() as session:
            session.execute(text("DELETE FROM final_schedule"))
            session.execute(text("DELETE FROM waiting_list_outreach_attempts"))
            session.execute(text("DELETE FROM waiting_list"))
            session.execute(text("DELETE FROM visits WHERE visit_id LIKE 'VIS-BF-%'"))
            session.execute(text("DELETE FROM call_responses"))
            session.commit()
            seed_database(session, service_date=date(2026, 12, 30))

            customers = CustomerRepository(session).list_all()
            visits = VisitRepository(session).list_by_date(date(2026, 12, 31))
            technicians = TechnicianRepository(session).list_all()
            waiting_list = WaitingListRepository(session).list_fifo()

        orig_visit = next(v for v in visits if v.visit_id == "VIS-001")
        wl_inputs = {
            waiting_list[0].customer_id: {
                "answered": True,
                "ivr_inputs": ["2", "1"],
                "detail_messages": ["AC not cooling, near Temple, 11:00-13:00."],
            }
        }

        now_fn = lambda: datetime(2026, 12, 30, 10, 0, tzinfo=ZoneInfo("Asia/Kolkata"))
        worker1 = WaitingListBackfillCoordinator(
            detail_agent=DetailAgent(extractor=_SlowExtractor()),
            decision_agent=DecisionAgent(),
            persistence_service=PersistenceService(factory1, _NoopMongoDB()),
            now_fn=now_fn,
        )
        worker2 = WaitingListBackfillCoordinator(
            detail_agent=DetailAgent(extractor=_SlowExtractor()),
            decision_agent=DecisionAgent(),
            persistence_service=PersistenceService(factory2, _NoopMongoDB()),
            now_fn=now_fn,
        )

        barrier = threading.Barrier(2)
        results = []
        lock = threading.Lock()

        def _run(coord: WaitingListBackfillCoordinator) -> None:
            barrier.wait()
            res, _ = coord.run_backfill(
                original_visit=orig_visit,
                waiting_list=waiting_list,
                customers=customers,
                existing_visits=visits,
                technicians=technicians,
                backfill_inputs=wl_inputs,
            )
            with lock:
                results.append(res)

        t1 = threading.Thread(target=_run, args=(worker1,))
        t2 = threading.Thread(target=_run, args=(worker2,))
        t1.start()
        t2.start()
        t1.join(timeout=15)
        t2.join(timeout=15)

        assert len(results) == 2
        statuses = sorted(r.status.value for r in results)
        assert statuses == [
            BackfillOutcomeStatus.BACKFILL_FAILED.value,
            BackfillOutcomeStatus.REPLACEMENT_SCHEDULED.value,
        ]
        failed = next(r for r in results if r.status == BackfillOutcomeStatus.BACKFILL_FAILED)
        assert failed.attempts == []

        with factory1() as session:
            replacements = session.scalars(
                select(VisitORM).where(VisitORM.replaces_visit_id == "VIS-001")
            ).all()
            outreach_rows = session.scalars(
                select(WaitingListOutreachAttemptORM).where(
                    WaitingListOutreachAttemptORM.original_visit_id == "VIS-001"
                )
            ).all()
            assert len(replacements) == 1
            assert len(outreach_rows) == 1
            assert len(FinalScheduleRepository(session).list_by_date(orig_visit.appointment_date)) == 1
    finally:
        engine1.dispose()
        engine2.dispose()


def test_live_postgres_durable_checkpoint_recovery_across_restart() -> None:
    """Verify PostgresSaver persists interrupted state and resumes across app restart."""
    from datetime import datetime
    from uuid import uuid4
    from zoneinfo import ZoneInfo

    from langgraph.types import Command
    from sqlalchemy import text

    from app.db import create_db_engine, create_session_factory, seed_database
    from app.main import RepairFlowApplication
    from app.orchestration.checkpointer import create_checkpointer
    from app.orchestration.demo_doubles import OfflineDemoExtractor
    from app.repositories import CustomerRepository, TechnicianRepository, VisitRepository
    from app.schemas import HumanDecisionAction

    class _NoopMongoCol:
        def insert_one(self, doc):  # type: ignore[no-untyped-def]
            return None

        def replace_one(self, filter_doc, replacement, upsert=False):  # type: ignore[no-untyped-def]
            return None

    class _NoopMongoDB:
        def __getitem__(self, name: str) -> _NoopMongoCol:
            return _NoopMongoCol()

    engine = create_db_engine(TEST_PG_URL)
    factory = create_session_factory(engine)
    with factory() as session:
        session.execute(text("DELETE FROM final_schedule"))
        session.execute(text("DELETE FROM waiting_list_outreach_attempts"))
        session.execute(text("DELETE FROM visits WHERE visit_id LIKE 'VIS-BF-%'"))
        session.execute(text("DELETE FROM call_responses"))
        session.commit()
        seed_database(session, service_date=date(2026, 12, 30))
        customers = CustomerRepository(session).list_all()
        visits = VisitRepository(session).list_by_date(date(2026, 12, 31))
        technicians = TechnicianRepository(session).list_all()
    engine.dispose()

    thread_id = f"pg-ckpt-{uuid4().hex[:8]}"
    now_fn = lambda: datetime(2026, 12, 30, 10, 0, tzinfo=ZoneInfo("Asia/Kolkata"))

    cp1 = create_checkpointer(TEST_PG_URL, prefer_postgres=True, require_durable=True)
    assert cp1.backend == "postgres"
    assert cp1.is_durable is True
    with RepairFlowApplication(
        pg_engine=create_db_engine(TEST_PG_URL),
        mongo_db=_NoopMongoDB(),
        checkpointer_handle=cp1,
        detail_extractor=OfflineDemoExtractor(),
        now_fn=now_fn,
    ) as app1:
        interrupted = app1.graph.invoke(
            {
                "workflow_id": "WF-PG-CKPT",
                "customer_id": customers[0].customer_id,
                "visit_id": visits[0].visit_id,
                "customer": customers[0],
                "visit": visits[0],
                "customers": [customers[0]],
                "visits": [visits[0]],
                "technicians": technicians,
                "waiting_list": [],
                "appointment_date": visits[0].appointment_date,
                "calling_answered": True,
                "calling_inputs": ["2", "1"],
                "customer_messages": ["My AC has a burning smell, near Metro Pillar 42, 11:00-13:00."],
                "message_cursor": 0,
                "conversation_history": [],
                "errors": [],
                "execution_history": [],
                "persistence_outcomes": [],
            },
            config={"configurable": {"thread_id": thread_id}},
        )
        assert "__interrupt__" in interrupted
    cp1.close()

    cp2 = create_checkpointer(TEST_PG_URL, prefer_postgres=True, require_durable=True)
    with RepairFlowApplication(
        pg_engine=create_db_engine(TEST_PG_URL),
        mongo_db=_NoopMongoDB(),
        checkpointer_handle=cp2,
        detail_extractor=OfflineDemoExtractor(),
        now_fn=now_fn,
    ) as app2:
        resumed = app2.graph.invoke(
            Command(
                resume={
                    "action": HumanDecisionAction.REJECT_SCHEDULE.value,
                    "reviewer": "pg_ckpt_tester",
                    "notes": "Confirmed after restart.",
                }
            ),
            config={"configurable": {"thread_id": thread_id}},
        )
        assert resumed["workflow_status"] == "human_rejected"
        assert "human_escalation_node" in resumed["execution_history"]
    cp2.close()
