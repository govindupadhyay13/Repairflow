"""End-to-end integration tests exercising RepairFlowApplication and LangGraph."""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from app.db import create_db_engine, init_db, seed_database
from app.main import RepairFlowApplication
from app.orchestration.checkpointer import CheckpointerHandle
from app.repositories import (
    AgentDecisionLogRepository,
    CallTranscriptRepository,
    FinalScheduleRepository,
)
from app.schemas import (
    AllocationStatus,
    ApplianceType,
    CustomerInteractionInput,
    HumanDecisionAction,
    RepairDetails,
    TimeSlot,
)
from app.services import CallLogger
from app.utils import load_all_datasets

IST = ZoneInfo("Asia/Kolkata")
TARGET_DATE = date(2026, 12, 31)


class _InMemoryCollection:
    def __init__(self) -> None:
        self.docs: list[dict[str, Any]] = []
        self.fail_on_insert = False

    def insert_one(self, doc: dict[str, Any]) -> None:
        if self.fail_on_insert:
            raise RuntimeError("Simulated MongoDB outage")
        self.docs.append(dict(doc))

    def replace_one(
        self, filter_doc: dict[str, Any], replacement: dict[str, Any], upsert: bool = False
    ) -> None:
        if self.fail_on_insert:
            raise RuntimeError("Simulated MongoDB outage")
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
    def __init__(self) -> None:
        self._cols: dict[str, _InMemoryCollection] = {}

    def __getitem__(self, name: str) -> _InMemoryCollection:
        return self._cols.setdefault(name, _InMemoryCollection())


class _E2EDetailExtractor:
    def __init__(self, details: RepairDetails) -> None:
        self._details = details

    def extract(self, **kwargs) -> RepairDetails:
        return self._details


def _now() -> datetime:
    return datetime(2026, 12, 30, 10, 0, tzinfo=IST)


def test_e2e_application_startup_daily_schedule_and_shutdown(tmp_path: Path) -> None:
    """E2E: RepairFlowApplication starts, runs 10-visit daily graph, persists, and closes."""
    engine = create_db_engine("sqlite:///:memory:")
    init_db(engine)
    mongo_db = _InMemoryMongoDB()

    with RepairFlowApplication(
        pg_engine=engine,
        mongo_db=mongo_db,
        detail_extractor=_E2EDetailExtractor(
            RepairDetails(
                appliance_problem="AC not cooling",
                address_landmark="Near Hanuman temple",
                preferred_time_slot="11:00-13:00",
            )
        ),
        call_logger=CallLogger(log_dir=tmp_path),
        now_fn=_now,
        prefer_postgres_checkpointer=False,
    ) as app:
        health = app.verify_health()
        assert health.postgres_available is True
        assert health.mongo_available is True
        assert health.checkpointer_backend == "memory"

        with app.pg_session_factory() as session:
            seed_database(session, service_date=date(2026, 12, 30))

        datasets = load_all_datasets(service_date=date(2026, 12, 30))
        result = app.graph.invoke(
            {
                "workflow_id": "WF-E2E-DAY",
                "call_id": "CALL-E2E-1",
                "customer_id": datasets.customers[0].customer_id,
                "visit_id": datasets.visits[0].visit_id,
                "customer": datasets.customers[0],
                "visit": datasets.visits[0],
                "customers": datasets.customers,
                "visits": datasets.visits,
                "technicians": datasets.technicians,
                "waiting_list": datasets.waiting_list,
                "interactions": {
                    "CUST-101": CustomerInteractionInput(
                        customer_id="CUST-101",
                        appliance_type=ApplianceType.AIR_CONDITIONER,
                        requested_slot=TimeSlot.EVENING_LATE,
                    )
                },
                "appointment_date": TARGET_DATE,
                "calling_answered": True,
                "calling_inputs": ["2", "1"],
                "customer_messages": ["AC not cooling, near Hanuman temple, 11:00-13:00."],
                "message_cursor": 0,
                "conversation_history": [],
                "errors": [],
                "execution_history": [],
                "persistence_outcomes": [],
            },
            config={"configurable": {"thread_id": "e2e-day-thread"}},
        )

        decision = result["schedule_decision"]
        assert decision is not None
        assert decision.validation_passed is True
        assert any(
            o.allocation_status == AllocationStatus.WAITING_LIST_ASSIGNED
            for o in decision.waiting_list_outcomes
        )
        with app.pg_session_factory() as session:
            persisted = FinalScheduleRepository(session).list_by_date(TARGET_DATE)
            assert len(persisted) >= 3
        assert len(CallTranscriptRepository(mongo_db).find_by_customer("CUST-001")) == 1
        assert len(AgentDecisionLogRepository(mongo_db).find_by_visit("VIS-001")) >= 1


def test_e2e_checkpoint_recovery_across_app_restart(tmp_path: Path) -> None:
    """E2E: Interrupted workflow resumes cleanly in a new RepairFlowApplication instance."""
    engine = create_db_engine("sqlite:///:memory:")
    init_db(engine)
    mongo_db = _InMemoryMongoDB()
    shared_saver = MemorySaver()
    shared_handle = CheckpointerHandle(
        checkpointer=shared_saver,
        backend="memory",
        is_durable=False,
    )
    datasets = load_all_datasets(service_date=date(2026, 12, 30))
    thread_cfg = {"configurable": {"thread_id": "restart-thread-001"}}

    # Process 1: Start workflow -> pauses at human_escalation_node
    with RepairFlowApplication(
        pg_engine=engine,
        mongo_db=mongo_db,
        checkpointer_handle=shared_handle,
        detail_extractor=_E2EDetailExtractor(
            RepairDetails(
                appliance_problem="AC has burning smell",
                address_landmark="Near Park",
                preferred_time_slot="11:00-13:00",
            )
        ),
        call_logger=CallLogger(log_dir=tmp_path),
        now_fn=_now,
    ) as app_before_restart:
        paused = app_before_restart.graph.invoke(
            {
                "workflow_id": "WF-RESTART",
                "call_id": "CALL-RESTART",
                "customer_id": datasets.customers[0].customer_id,
                "visit_id": datasets.visits[0].visit_id,
                "customer": datasets.customers[0],
                "visit": datasets.visits[0],
                "customers": [datasets.customers[0]],
                "visits": [datasets.visits[0]],
                "technicians": datasets.technicians,
                "waiting_list": [],
                "appointment_date": TARGET_DATE,
                "calling_answered": True,
                "calling_inputs": ["2", "1"],
                "customer_messages": ["My AC has a burning smell!"],
                "message_cursor": 0,
                "conversation_history": [],
                "errors": [],
                "execution_history": [],
                "persistence_outcomes": [],
            },
            config=thread_cfg,
        )
        assert "__interrupt__" in paused
        assert paused["execution_history"] == ["calling_node", "detail_node"]

    # Process 2: Brand-new RepairFlowApplication resumes the same thread_id
    with RepairFlowApplication(
        pg_engine=engine,
        mongo_db=mongo_db,
        checkpointer_handle=shared_handle,
        call_logger=CallLogger(log_dir=tmp_path),
        now_fn=_now,
    ) as app_after_restart:
        resumed = app_after_restart.graph.invoke(
            Command(
                resume={
                    "action": "approve_schedule",
                    "reviewer": "supervisor_1",
                    "notes": "Resumed after restart",
                }
            ),
            config=thread_cfg,
        )
        assert resumed["workflow_status"] == "human_approved"
        assert resumed["human_decision"].action == HumanDecisionAction.APPROVE_SCHEDULE
        assert resumed["execution_history"] == [
            "calling_node",
            "detail_node",
            "human_escalation_node",
        ]
        assert len(resumed["conversation_history"]) >= 4


def test_e2e_database_failure_during_workflow_is_reported(tmp_path: Path) -> None:
    """E2E: MongoDB outage during workflow is surfaced without crashing decision."""
    engine = create_db_engine("sqlite:///:memory:")
    init_db(engine)
    mongo_db = _InMemoryMongoDB()
    mongo_db["call_transcripts"].fail_on_insert = True
    datasets = load_all_datasets(service_date=date(2026, 12, 30))

    with RepairFlowApplication(
        pg_engine=engine,
        mongo_db=mongo_db,
        detail_extractor=_E2EDetailExtractor(
            RepairDetails(
                appliance_problem="AC not cooling",
                address_landmark="Near Temple",
                preferred_time_slot="11:00-13:00",
            )
        ),
        call_logger=CallLogger(log_dir=tmp_path),
        now_fn=_now,
        prefer_postgres_checkpointer=False,
    ) as app:
        with app.pg_session_factory() as session:
            seed_database(session, service_date=date(2026, 12, 30))

        result = app.graph.invoke(
            {
                "workflow_id": "WF-DB-FAIL",
                "call_id": "CALL-DB-FAIL",
                "customer_id": datasets.customers[0].customer_id,
                "visit_id": datasets.visits[0].visit_id,
                "customer": datasets.customers[0],
                "visit": datasets.visits[0],
                "customers": [datasets.customers[0]],
                "visits": [datasets.visits[0]],
                "technicians": datasets.technicians,
                "waiting_list": [],
                "appointment_date": TARGET_DATE,
                "calling_answered": True,
                "calling_inputs": ["2", "1"],
                "customer_messages": ["AC not cooling, near Temple, 11:00-13:00."],
                "message_cursor": 0,
                "conversation_history": [],
                "errors": [],
                "execution_history": [],
                "persistence_outcomes": [],
            },
            config={"configurable": {"thread_id": "e2e-db-fail"}},
        )

        assert result["schedule_decision"] is not None
        assert result["schedule_decision"].validation_passed is True
        assert any("MongoDB transcript persistence failed" in e for e in result["errors"])


def test_strict_startup_mode_fails_without_durable_postgres_and_mongo() -> None:
    """Strict startup mode must fail explicitly rather than silently downgrading."""
    import pytest
    from app.orchestration.checkpointer import create_checkpointer

    with pytest.raises(RuntimeError, match="Durable PostgreSQL checkpointer"):
        create_checkpointer(postgres_url="", prefer_postgres=True, require_durable=True)

    with pytest.raises(RuntimeError, match="Durable PostgreSQL checkpointer"):
        create_checkpointer(
            postgres_url="postgresql+psycopg://invalid:invalid@127.0.0.1:1/nonexistent",
            prefer_postgres=True,
            require_durable=True,
        )

    engine = create_db_engine("sqlite:///:memory:")
    init_db(engine)
    with pytest.raises(RuntimeError, match="durable PostgreSQL checkpointer"):
        RepairFlowApplication(
            pg_engine=engine,
            mongo_db=_InMemoryMongoDB(),
            checkpointer_handle=CheckpointerHandle(
                checkpointer=MemorySaver(), backend="memory", is_durable=False
            ),
            startup_mode="strict",
        )

    bad_pg_engine = create_db_engine(
        "postgresql+psycopg://invalid:invalid@127.0.0.1:1/nonexistent?connect_timeout=2"
    )
    with pytest.raises(RuntimeError, match="Strict startup health check failed"):
        RepairFlowApplication(
            pg_engine=bad_pg_engine,
            mongo_db=_InMemoryMongoDB(),
            checkpointer_handle=CheckpointerHandle(
                checkpointer=MemorySaver(), backend="postgres", is_durable=True
            ),
            startup_mode="strict",
        )
    bad_pg_engine.dispose()
    engine.dispose()


def test_development_startup_reports_memory_checkpointer_fallback() -> None:
    """Development mode falls back to MemorySaver and reports backend accurately."""
    engine = create_db_engine("sqlite:///:memory:")
    init_db(engine)
    with RepairFlowApplication(
        pg_engine=engine,
        mongo_db=_InMemoryMongoDB(),
        prefer_postgres_checkpointer=False,
        startup_mode="development",
    ) as app:
        health = app.verify_health()
        assert health.postgres_available is True
        assert health.mongo_available is True
        assert health.checkpointer_backend == "memory"
