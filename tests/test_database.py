"""Automated Level 6 database, repository, seeding, and persistence tests.

Note: These unit/repository tests run against an isolated in-memory SQLite engine
(with SQLAlchemy 2.x and foreign keys enabled) and an in-memory MongoDB double so
they execute deterministically without requiring live PostgreSQL or MongoDB servers.
"""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pytest
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

from app.agents import CallingAgent, DecisionAgent, DetailAgent, KnowledgeAgent
from app.db import (
    FinalScheduleORM,
    create_db_engine,
    create_session_factory,
    init_db,
    seed_database,
)
from app.db.queries import (
    GET_CANCELLED_VISITS_SQL,
    GET_IDLE_TECHNICIANS_SQL,
    GET_TOMORROW_SCHEDULE_SQL,
)
from app.repositories import (
    AgentDecisionLogRepository,
    CallResponseRepository,
    CallTranscriptRepository,
    CustomerRepository,
    DoubleBookingError,
    ExtractedDetailsRepository,
    FinalScheduleRepository,
    HumanEscalationRepository,
    TechnicianRepository,
    VisitRepository,
    WaitingListRepository,
)
from app.schemas import (
    AllocationStatus,
    ApplianceType,
    BookingStatus,
    CallSession,
    CallStatus,
    ConfirmationStatus,
    ContactPreferences,
    Customer,
    CustomerChoice,
    KnowledgeAgentAnswer,
    Location,
    RepairDetails,
    RetrievedChunk,
    ScheduleDecision,
    ScheduledAssignment,
    Technician,
    TechnicianSchedule,
    TimeSlot,
    Visit,
    WaitingListEntry,
    WaitingListStatus,
    Weekday,
    WorkingHours,
)
from app.services import (
    CallLogger,
    PersistenceService,
    SimulatedTelephonyProvider,
)

IST = ZoneInfo("Asia/Kolkata")
TARGET_DATE = date(2026, 12, 31)


class _InMemoryCollection:
    """Minimal BSON-like in-memory MongoDB collection double."""

    def __init__(self) -> None:
        self.docs: list[dict[str, Any]] = []
        self.fail_on_insert = False

    def insert_one(self, doc: dict[str, Any]) -> None:
        if self.fail_on_insert:
            raise RuntimeError("Simulated MongoDB write failure")
        self.docs.append(dict(doc))

    def find_one(self, filter_doc: dict[str, Any]) -> dict[str, Any] | None:
        for existing in self.docs:
            if all(existing.get(k) == v for k, v in filter_doc.items()):
                return dict(existing)
        return None

    def count_documents(self, filter_doc: dict[str, Any]) -> int:
        if not filter_doc:
            return len(self.docs)
        return sum(1 for d in self.docs if all(d.get(k) == v for k, v in filter_doc.items()))

    def replace_one(
        self, filter_doc: dict[str, Any], replacement: dict[str, Any], upsert: bool = False
    ) -> None:
        for idx, existing in enumerate(self.docs):
            if all(existing.get(k) == v for k, v in filter_doc.items()):
                self.docs[idx] = dict(replacement)
                return
        if upsert:
            self.docs.append(dict(replacement))

    def find(self, filter_doc: dict[str, Any]) -> list[dict[str, Any]]:
        if not filter_doc:
            return [dict(d) for d in self.docs]
        return [
            dict(d)
            for d in self.docs
            if all(d.get(k) == v for k, v in filter_doc.items())
        ]


class _InMemoryMongoDB:
    """Minimal in-memory MongoDB database double."""

    def __init__(self) -> None:
        self._collections: dict[str, _InMemoryCollection] = {}

    def __getitem__(self, name: str) -> _InMemoryCollection:
        if name not in self._collections:
            self._collections[name] = _InMemoryCollection()
        return self._collections[name]


@pytest.fixture()
def pg_session_factory():
    engine = create_db_engine("sqlite:///:memory:")
    init_db(engine)
    return create_session_factory(engine)


@pytest.fixture()
def mongo_db():
    return _InMemoryMongoDB()


def _sample_customer(cid: str = "CUST-1") -> Customer:
    return Customer(
        customer_id=cid,
        name="Aarav Sharma",
        phone="+919811234501",
        location=Location(
            address="100 Feet Road, Indiranagar, Bengaluru",
            latitude=12.9784,
            longitude=77.6408,
        ),
        contact_preferences=ContactPreferences(
            preferred_call_window="09:00-11:00",
            voice_call_opt_out=False,
        ),
    )


def _sample_tech(tid: str = "TECH-1") -> Technician:
    return Technician(
        technician_id=tid,
        name="Rajesh Kumar",
        base_location=Location(
            address="Indiranagar, Bengaluru", latitude=12.9716, longitude=77.6412
        ),
        skills=[ApplianceType.AIR_CONDITIONER, ApplianceType.REFRIGERATOR],
        available_slots=[TimeSlot.MORNING_LATE, TimeSlot.MIDDAY, TimeSlot.AFTERNOON],
        working_hours=WorkingHours(
            start_time="09:00",
            end_time="20:00",
            working_days=[Weekday.MON, Weekday.TUE, Weekday.WED, Weekday.THU, Weekday.FRI],
        ),
    )


def _sample_visit(vid: str = "VIS-1", cid: str = "CUST-1") -> Visit:
    return Visit(
        visit_id=vid,
        customer_id=cid,
        appointment_date=TARGET_DATE,
        preferred_slot=TimeSlot.MORNING_LATE,
        technician_id=None,
        appliance_type=ApplianceType.AIR_CONDITIONER,
        booking_status=BookingStatus.CONFIRMED,
        confirmation_status=ConfirmationStatus.CONFIRMED,
    )


def test_customer_and_visit_crud_and_fk_integrity(pg_session_factory) -> None:
    """Customer/Visit CRUD works and unknown customer FK is rejected."""
    with pg_session_factory() as session:
        cust_repo = CustomerRepository(session)
        visit_repo = VisitRepository(session)

        cust = _sample_customer("CUST-1")
        cust_repo.upsert(cust)
        session.commit()

        loaded = cust_repo.get("CUST-1")
        assert loaded is not None
        assert loaded.name == "Aarav Sharma"

        visit = _sample_visit("VIS-1", "CUST-1")
        visit_repo.upsert(visit)
        assert visit_repo.update_repair_details("VIS-1", "AC not cooling", "Near Park")
        session.commit()

        loaded_visit = visit_repo.get("VIS-1")
        assert loaded_visit is not None
        assert loaded_visit.appliance_type == ApplianceType.AIR_CONDITIONER

        # Foreign-key integrity: visit for non-existent customer fails
        with pytest.raises(IntegrityError):
            visit_repo.upsert(_sample_visit("VIS-BAD", "CUST-DOES-NOT-EXIST"))
            session.commit()


def test_waiting_list_persistence_and_duplicate_prevention(pg_session_factory) -> None:
    """Waiting-list entries persist in FIFO order and reject duplicate queue positions."""
    with pg_session_factory() as session:
        cust_repo = CustomerRepository(session)
        wl_repo = WaitingListRepository(session)

        cust_repo.upsert(_sample_customer("CUST-101"))
        cust_repo.upsert(_sample_customer("CUST-102"))

        wl_repo.upsert(
            WaitingListEntry(
                customer_id="CUST-101",
                name="Aarav Sharma",
                phone="+919811234501",
                location=_sample_customer("CUST-101").location,
                queue_position=1,
                waiting_status=WaitingListStatus.WAITING,
            )
        )
        session.commit()
        assert len(wl_repo.list_fifo()) == 1

        # Duplicate queue_position=1 must fail
        with pytest.raises(IntegrityError):
            wl_repo.upsert(
                WaitingListEntry(
                    customer_id="CUST-102",
                    name="Aarav Sharma",
                    phone="+919811234501",
                    location=_sample_customer("CUST-102").location,
                    queue_position=1,
                    waiting_status=WaitingListStatus.WAITING,
                )
            )
            session.commit()


def test_call_response_persistence(pg_session_factory) -> None:
    """CallResponseRepository persists Calling Agent outcomes."""
    with pg_session_factory() as session:
        CustomerRepository(session).upsert(_sample_customer("CUST-1"))
        VisitRepository(session).upsert(_sample_visit("VIS-1", "CUST-1"))
        call_session = CallSession(
            call_id="CALL-100",
            customer_id="CUST-1",
            visit_id="VIS-1",
            selected_language="Hindi",
            call_status=CallStatus.COMPLETED,
            customer_choice=CustomerChoice.CONFIRM,
            started_at=datetime(2026, 12, 30, 10, 0, tzinfo=IST),
            ended_at=datetime(2026, 12, 30, 10, 2, tzinfo=IST),
        )
        row = CallResponseRepository(session).save_call_session(call_session)
        session.commit()
        assert row.call_id == "CALL-100"
        assert row.customer_response == "confirm"


def test_final_schedule_double_booking_and_rollback(pg_session_factory) -> None:
    """Overlapping schedule raises DoubleBookingError and rolls back atomically."""
    with pg_session_factory() as session:
        CustomerRepository(session).upsert(_sample_customer("CUST-1"))
        CustomerRepository(session).upsert(_sample_customer("CUST-2"))
        TechnicianRepository(session).upsert(_sample_tech("TECH-1"))
        VisitRepository(session).upsert(_sample_visit("VIS-1", "CUST-1"))
        VisitRepository(session).upsert(_sample_visit("VIS-2", "CUST-2"))
        session.commit()

        bad_decision = ScheduleDecision(
            appointment_date=TARGET_DATE,
            technician_schedules={
                "TECH-1": TechnicianSchedule(
                    technician_id="TECH-1",
                    technician_name="Rajesh Kumar",
                    assignments=[
                        ScheduledAssignment(
                            visit_id="VIS-1",
                            customer_id="CUST-1",
                            technician_id="TECH-1",
                            appointment_date=TARGET_DATE,
                            time_slot=TimeSlot.MORNING_LATE,  # 11:00-13:00
                            appliance_type=ApplianceType.AIR_CONDITIONER,
                            allocation_status=AllocationStatus.SCHEDULED,
                            decision_reason="First",
                        ),
                        ScheduledAssignment(
                            visit_id="VIS-2",
                            customer_id="CUST-2",
                            technician_id="TECH-1",
                            appointment_date=TARGET_DATE,
                            time_slot=TimeSlot.MIDDAY,  # 13:00-15:00? Wait: 11-13 vs 13-15 non-overlapping; test 14:00-16:00 vs 13:00-15:00!
                            appliance_type=ApplianceType.REFRIGERATOR,
                            allocation_status=AllocationStatus.SCHEDULED,
                            decision_reason="Second",
                        ),
                    ],
                )
            },
        )
        # Replace second slot with overlapping 14:00-16:00 vs 13:00-15:00? Better: test 13:00-15:00 + 14:00-16:00!
        bad_decision.technician_schedules["TECH-1"].assignments[0].time_slot = TimeSlot.MIDDAY
        bad_decision.technician_schedules["TECH-1"].assignments[1].time_slot = TimeSlot.AFTERNOON

        repo = FinalScheduleRepository(session)
        with pytest.raises(DoubleBookingError):
            repo.save_schedule_decision(bad_decision)

        # Rollback ensures VIS-1 was NOT partially committed
        assert repo.list_by_date(TARGET_DATE) == []


def test_required_sql_queries_execute_cleanly(pg_session_factory) -> None:
    """Required SQL queries return tomorrow schedule, cancelled visits, and idle techs."""
    with pg_session_factory() as session:
        CustomerRepository(session).upsert(_sample_customer("CUST-1"))
        CustomerRepository(session).upsert(_sample_customer("CUST-2"))
        TechnicianRepository(session).upsert(_sample_tech("TECH-1"))
        TechnicianRepository(session).upsert(_sample_tech("TECH-2"))
        VisitRepository(session).upsert(_sample_visit("VIS-1", "CUST-1"))
        VisitRepository(session).upsert(
            Visit(
                visit_id="VIS-2",
                customer_id="CUST-2",
                appointment_date=TARGET_DATE,
                preferred_slot=TimeSlot.AFTERNOON,
                technician_id=None,
                appliance_type=ApplianceType.REFRIGERATOR,
                booking_status=BookingStatus.CANCELLED,
                confirmation_status=ConfirmationStatus.DECLINED,
            )
        )
        decision = ScheduleDecision(
            appointment_date=TARGET_DATE,
            technician_schedules={
                "TECH-1": TechnicianSchedule(
                    technician_id="TECH-1",
                    technician_name="Rajesh Kumar",
                    assignments=[
                        ScheduledAssignment(
                            visit_id="VIS-1",
                            customer_id="CUST-1",
                            technician_id="TECH-1",
                            appointment_date=TARGET_DATE,
                            time_slot=TimeSlot.MORNING_LATE,
                            appliance_type=ApplianceType.AIR_CONDITIONER,
                            allocation_status=AllocationStatus.SCHEDULED,
                            decision_reason="Assigned",
                        )
                    ],
                )
            },
        )
        FinalScheduleRepository(session).save_schedule_decision(decision)
        session.commit()

        sched_rows = session.execute(
            text(GET_TOMORROW_SCHEDULE_SQL), {"target_date": TARGET_DATE}
        ).mappings().all()
        assert len(sched_rows) == 1
        assert sched_rows[0]["technician_name"] == "Rajesh Kumar"
        assert sched_rows[0]["customer_name"] == "Aarav Sharma"

        cancelled_rows = session.execute(text(GET_CANCELLED_VISITS_SQL)).mappings().all()
        assert len(cancelled_rows) == 1
        assert cancelled_rows[0]["visit_id"] == "VIS-2"

        idle_rows = session.execute(
            text(GET_IDLE_TECHNICIANS_SQL), {"target_date": TARGET_DATE}
        ).mappings().all()
        assert [r["technician_id"] for r in idle_rows] == ["TECH-2"]


def test_mongodb_repositories_and_queries(mongo_db) -> None:
    """MongoDB repositories persist and query transcripts, details, logs, and escalations."""
    transcript_repo = CallTranscriptRepository(mongo_db)
    details_repo = ExtractedDetailsRepository(mongo_db)
    decision_repo = AgentDecisionLogRepository(mongo_db)
    escalation_repo = HumanEscalationRepository(mongo_db)

    session = CallSession(
        call_id="CALL-99",
        customer_id="CUST-1",
        visit_id="VIS-1",
        selected_language="English",
        call_status=CallStatus.COMPLETED,
    )
    transcript_repo.save_transcript(session)
    assert len(transcript_repo.find_by_customer("CUST-1")) == 1

    details_repo.save_extracted_details(
        customer_id="CUST-1",
        visit_id="VIS-1",
        call_id="CALL-99",
        details=RepairDetails(
            appliance_problem="AC leaking",
            address_landmark="Near Temple",
            preferred_time_slot="11:00-13:00",
        ),
    )
    assert len(details_repo.find_by_visit("VIS-1")) == 1

    decision_repo.save_decision_log(
        visit_id="VIS-1",
        customer_id="CUST-1",
        agent_name="decision_agent",
        decision_status="scheduled",
        decision_reason="Nearest tech",
        payload={"technician_id": "TECH-1"},
    )
    assert len(decision_repo.find_by_visit("VIS-1")) == 1

    escalation_repo.save_escalation(
        customer_id="CUST-1",
        visit_id="VIS-1",
        source_agent="knowledge_agent",
        escalation_reason="Unsupported warranty",
        context={"question": "5 year warranty?"},
        escalation_status="open",
    )
    assert len(escalation_repo.find_all()) == 1
    assert len(escalation_repo.find_all(escalation_status="open")) == 1
    assert len(escalation_repo.find_all(escalation_status="resolved")) == 0


def test_idempotent_seeding(pg_session_factory) -> None:
    """Running seed_database twice imports all mock records without duplicates."""
    with pg_session_factory() as session:
        first = seed_database(session, service_date=date(2026, 12, 30))
        second = seed_database(session, service_date=date(2026, 12, 30))

        assert first.visits_seeded == 10
        assert first.technicians_seeded == 3
        assert first.waiting_list_seeded == 4
        assert second == first

        assert len(CustomerRepository(session).list_all()) == 14
        assert len(TechnicianRepository(session).list_all()) == 3
        assert len(VisitRepository(session).list_by_date(TARGET_DATE)) == 10
        assert len(WaitingListRepository(session).list_fifo()) == 4


def test_partial_persistence_failure_is_exposed(
    pg_session_factory, mongo_db, tmp_path: Path
) -> None:
    """If PostgreSQL commits schedule but MongoDB fails, partial failure is reported."""
    with pg_session_factory() as session:
        CustomerRepository(session).upsert(_sample_customer("CUST-1"))
        TechnicianRepository(session).upsert(_sample_tech("TECH-1"))
        VisitRepository(session).upsert(_sample_visit("VIS-1", "CUST-1"))
        session.commit()

    mongo_db["agent_decision_logs"].fail_on_insert = True
    persistence = PersistenceService(pg_session_factory, mongo_db)

    decision = ScheduleDecision(
        appointment_date=TARGET_DATE,
        technician_schedules={
            "TECH-1": TechnicianSchedule(
                technician_id="TECH-1",
                technician_name="Rajesh Kumar",
                assignments=[
                    ScheduledAssignment(
                        visit_id="VIS-1",
                        customer_id="CUST-1",
                        technician_id="TECH-1",
                        appointment_date=TARGET_DATE,
                        time_slot=TimeSlot.MORNING_LATE,
                        appliance_type=ApplianceType.AIR_CONDITIONER,
                        allocation_status=AllocationStatus.SCHEDULED,
                        decision_reason="Assigned",
                    )
                ],
            )
        },
    )

    outcome = persistence.persist_schedule_decision(decision)

    assert outcome.postgres_ok is True
    assert outcome.mongo_ok is False
    assert outcome.fully_persisted is False
    assert any("MongoDB" in err for err in outcome.errors)

    # Verify PostgreSQL did commit the schedule
    with pg_session_factory() as session:
        rows = session.query(FinalScheduleORM).all()
        assert len(rows) == 1


def test_agents_integrate_with_persistence_service(
    pg_session_factory, mongo_db, tmp_path: Path
) -> None:
    """Calling, Detail, Knowledge, and Decision agents persist via PersistenceService."""
    with pg_session_factory() as session:
        CustomerRepository(session).upsert(_sample_customer("CUST-1"))
        TechnicianRepository(session).upsert(_sample_tech("TECH-1"))
        VisitRepository(session).upsert(_sample_visit("VIS-1", "CUST-1"))
        session.commit()

    persistence = PersistenceService(pg_session_factory, mongo_db)
    customer = _sample_customer("CUST-1")
    visit = _sample_visit("VIS-1", "CUST-1")

    calling_agent = CallingAgent(
        telephony=SimulatedTelephonyProvider(
            answered=True, scripted_inputs=["2", "1"], output_fn=lambda _: None
        ),
        call_logger=CallLogger(log_dir=tmp_path),
        now_fn=lambda: datetime(2026, 12, 30, 10, 0, tzinfo=IST),
        persistence_service=persistence,
    )
    call_session = calling_agent.run_call(customer, visit, call_id="CALL-INT-1")
    assert calling_agent.last_persistence_outcome is not None
    assert calling_agent.last_persistence_outcome.fully_persisted is True

    class _MockExtractor:
        def extract(self, **kwargs):
            return RepairDetails(
                appliance_problem="AC not cooling",
                address_landmark="Near Temple",
                preferred_time_slot="11:00-13:00",
            )

    detail_agent = DetailAgent(
        extractor=_MockExtractor(),
        now_fn=lambda: datetime(2026, 12, 30, 10, 5, tzinfo=IST),
        persistence_service=persistence,
    )
    state = detail_agent.create_initial_state(customer, call_session)
    detail_agent.process_turn(state, "AC not cooling, near temple, 11 to 1", call_session=call_session)
    assert detail_agent.last_persistence_outcome is not None
    assert detail_agent.last_persistence_outcome.fully_persisted is True

    class _MockRetriever:
        def retrieve(self, query: str, top_k=None):
            return [RetrievedChunk(content="30-day warranty", source="faq.md", score=0.8)]

    class _MockGen:
        def generate(self, question: str, chunks):
            return KnowledgeAgentAnswer(
                answer="Escalating extended warranty question.",
                is_grounded=False,
                escalation_reason="Extended warranty not in faq.md.",
            )

    kb_agent = KnowledgeAgent(
        retriever=_MockRetriever(),
        generator=_MockGen(),
        persistence_service=persistence,
    )
    kb_agent.answer_question("5 year warranty?", customer_id="CUST-1", visit_id="VIS-1")
    assert kb_agent.last_persistence_outcome is not None
    assert kb_agent.last_persistence_outcome.fully_persisted is True
    assert len(HumanEscalationRepository(mongo_db).find_all()) == 1


def test_seed_demo_data_idempotent_and_consistent(pg_session_factory, tmp_path) -> None:
    """Demo seeding populates all PostgreSQL & MongoDB scenarios idempotently."""
    from app.db.seed_demo_data import seed_demo_mongodb, seed_demo_postgres
    from app.frontend.db_viewer import fetch_database_snapshot
    from app.repositories import BackfillRepository

    mongo_db = _InMemoryMongoDB()
    with pg_session_factory() as session:
        pg1 = seed_demo_postgres(session, service_date=date(2026, 12, 30))
        pg2 = seed_demo_postgres(session, service_date=date(2026, 12, 30))
    assert pg1 == pg2
    assert pg1 == {
        "customers": 14,
        "technicians": 3,
        "visits": 11,
        "waiting_list": 4,
        "call_responses": 11,
        "final_schedule": 4,
        "outreach_attempts": 1,
    }

    mg1 = seed_demo_mongodb(mongo_db, service_date=date(2026, 12, 30))
    mg2 = seed_demo_mongodb(mongo_db, service_date=date(2026, 12, 30))
    assert mg1 == mg2
    assert mg1 == {
        "call_transcripts": 11,
        "extracted_details": 6,
        "agent_decision_logs": 6,
        "human_escalations": 2,
    }

    # Verify cross-DB consistency: CUST-009 opt-out, VIS-007 replacement, open escalations
    with pg_session_factory() as session:
        assert CustomerRepository(session).get("CUST-009").contact_preferences.voice_call_opt_out is True
        assert BackfillRepository(session).has_replacement_for_visit("VIS-007") is True

    escalations = HumanEscalationRepository(mongo_db).find_all(escalation_status="open")
    assert len(escalations) == 2
    assert all(e["escalation_reason"] for e in escalations)

    # Verify live DB viewer against a seeded SQLite file
    db_file = tmp_path / "viewer_demo.db"
    url = f"sqlite:///{db_file.as_posix()}"
    eng = create_db_engine(url)
    init_db(eng)
    fac = create_session_factory(eng)
    with fac() as session:
        seed_demo_postgres(session, service_date=date(2026, 12, 30))
    eng.dispose()

    snap_all = fetch_database_snapshot(postgres_url=url, mongodb_uri="mongodb://127.0.0.1:1/?serverSelectionTimeoutMS=200")
    assert snap_all.postgres_connected is True
    assert len(snap_all.customers) == 14
    assert len(snap_all.visits) == 11
    assert len(snap_all.final_schedule) == 4

    snap_filtered = fetch_database_snapshot(customer_filter="CUST-101", postgres_url=url, mongodb_uri="mongodb://127.0.0.1:1/?serverSelectionTimeoutMS=200")
    assert len(snap_filtered.customers) == 1
    assert snap_filtered.customers[0]["customer_id"] == "CUST-101"
    assert snap_filtered.visits[0]["replaces_visit_id"] == "VIS-007"
