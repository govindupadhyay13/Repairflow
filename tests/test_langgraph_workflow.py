"""Automated tests for Level 7 LangGraph multi-agent orchestration."""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pytest
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from app.config import get_settings
from app.db import create_db_engine, create_session_factory, init_db
from app.orchestration import build_repairflow_graph, configure_langsmith_env
from app.utils import load_all_datasets
from app.repositories import (
    AgentDecisionLogRepository,
    CallTranscriptRepository,
    CustomerRepository,
    ExtractedDetailsRepository,
    FinalScheduleRepository,
    HumanEscalationRepository,
    TechnicianRepository,
    VisitRepository,
)
from app.schemas import (
    AllocationStatus,
    ApplianceType,
    BookingStatus,
    CallStatus,
    ConfirmationStatus,
    ContactPreferences,
    Customer,
    CustomerChoice,
    HumanDecisionAction,
    KnowledgeAgentAnswer,
    Location,
    RepairDetails,
    RetrievedChunk,
    Technician,
    TimeSlot,
    Visit,
    Weekday,
    WorkingHours,
)
from app.services import CallLogger, PersistenceService

IST = ZoneInfo("Asia/Kolkata")
TARGET_DATE = date(2026, 12, 31)


class _InMemoryCollection:
    def __init__(self) -> None:
        self.docs: list[dict[str, Any]] = []
        self.fail_on_insert = False

    def insert_one(self, doc: dict[str, Any]) -> None:
        if self.fail_on_insert:
            raise RuntimeError("Simulated MongoDB write failure")
        self.docs.append(dict(doc))

    def replace_one(self, filter_doc: dict[str, Any], replacement: dict[str, Any], upsert: bool = False) -> None:
        for idx, existing in enumerate(self.docs):
            if all(existing.get(k) == v for k, v in filter_doc.items()):
                self.docs[idx] = dict(replacement)
                return
        if upsert:
            self.docs.append(dict(replacement))

    def find(self, filter_doc: dict[str, Any]) -> list[dict[str, Any]]:
        if not filter_doc:
            return [dict(d) for d in self.docs]
        return [dict(d) for d in self.docs if all(d.get(k) == v for k, v in filter_doc.items())]


class _InMemoryMongoDB:
    def __init__(self) -> None:
        self._cols: dict[str, _InMemoryCollection] = {}

    def __getitem__(self, name: str) -> _InMemoryCollection:
        return self._cols.setdefault(name, _InMemoryCollection())


class _ScriptedDetailExtractor:
    def __init__(self, responses: list[Any]) -> None:
        self._responses = list(responses)

    def extract(self, **kwargs) -> RepairDetails:
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class _MockRetriever:
    def __init__(self, chunks: list[RetrievedChunk]) -> None:
        self._chunks = chunks
        self.called = False

    def retrieve(self, query: str, top_k: int | None = None) -> list[RetrievedChunk]:
        self.called = True
        return self._chunks


class _MockKnowledgeGenerator:
    def __init__(self, answer: KnowledgeAgentAnswer) -> None:
        self._answer = answer

    def generate(self, question: str, chunks: list[RetrievedChunk]) -> KnowledgeAgentAnswer:
        return self._answer


def _customer() -> Customer:
    return Customer(
        customer_id="CUST-1",
        name="Aarav Sharma",
        phone="+919811234501",
        location=Location(address="Indiranagar, Bengaluru", latitude=12.9784, longitude=77.6408),
        contact_preferences=ContactPreferences(preferred_call_window="09:00-11:00", voice_call_opt_out=False),
    )


def _technician() -> Technician:
    return Technician(
        technician_id="TECH-1",
        name="Rajesh Kumar",
        base_location=Location(address="Indiranagar, Bengaluru", latitude=12.9716, longitude=77.6412),
        skills=[ApplianceType.AIR_CONDITIONER, ApplianceType.REFRIGERATOR],
        available_slots=[TimeSlot.MORNING_LATE, TimeSlot.AFTERNOON, TimeSlot.EVENING_EARLY],
        working_hours=WorkingHours(
            start_time="09:00",
            end_time="20:00",
            working_days=[Weekday.MON, Weekday.TUE, Weekday.WED, Weekday.THU, Weekday.FRI],
        ),
    )


def _visit(
    slot: TimeSlot = TimeSlot.MORNING_LATE,
    booking: BookingStatus = BookingStatus.SCHEDULED,
    confirmation: ConfirmationStatus = ConfirmationStatus.PENDING,
) -> Visit:
    return Visit(
        visit_id="VIS-1",
        customer_id="CUST-1",
        appointment_date=TARGET_DATE,
        preferred_slot=slot,
        technician_id=None,
        appliance_type=ApplianceType.AIR_CONDITIONER,
        booking_status=booking,
        confirmation_status=confirmation,
    )


def _base_state(
    *,
    workflow_id: str,
    calling_answered: bool = True,
    calling_inputs: list[str] | None = None,
    customer_messages: list[str] | None = None,
    visit: Visit | None = None,
) -> dict[str, Any]:
    v = visit or _visit()
    return {
        "workflow_id": workflow_id,
        "call_id": f"CALL-{workflow_id}",
        "customer_id": "CUST-1",
        "visit_id": v.visit_id,
        "customer": _customer(),
        "visit": v,
        "technicians": [_technician()],
        "waiting_list": [],
        "appointment_date": TARGET_DATE,
        "calling_answered": calling_answered,
        "calling_inputs": calling_inputs or ["2", "1"],
        "customer_messages": customer_messages or [],
        "message_cursor": 0,
        "conversation_history": [],
        "errors": [],
        "execution_history": [],
        "persistence_outcomes": [],
    }


def _now() -> datetime:
    return datetime(2026, 12, 30, 10, 0, tzinfo=IST)


def test_confirmed_customer_workflow_and_state_preservation(tmp_path: Path) -> None:
    """Confirmed customer runs calling -> detail -> decision and preserves state."""
    retriever = _MockRetriever([])
    graph = build_repairflow_graph(
        detail_extractor=_ScriptedDetailExtractor(
            [
                RepairDetails(
                    appliance_problem="AC not cooling",
                    address_landmark="Near Hanuman temple",
                    preferred_time_slot="11:00-13:00",
                )
            ]
        ),
        knowledge_retriever=retriever,
        call_logger=CallLogger(log_dir=tmp_path),
        now_fn=_now,
    )
    config = {"configurable": {"thread_id": "th-confirmed"}}
    result = graph.invoke(
        _base_state(
            workflow_id="WF-CONF",
            customer_messages=["AC not cooling, near Hanuman temple, 11:00-13:00."],
        ),
        config=config,
    )

    assert result["workflow_status"] == "completed"
    assert result["execution_history"] == ["calling_node", "detail_node", "decision_node"]
    assert retriever.called is False  # Knowledge agent not invoked unnecessarily
    assert result["call_session"].customer_choice == CustomerChoice.CONFIRM
    assert result["repair_details"].address_landmark == "Near Hanuman temple"
    assert result["schedule_decision"].validation_passed is True
    assignments = result["schedule_decision"].technician_schedules["TECH-1"].assignments
    assert len(assignments) == 1
    assert assignments[0].allocation_status == AllocationStatus.SCHEDULED
    assert len(result["conversation_history"]) > 0


def test_cancelled_customer_skips_detail_and_knowledge(tmp_path: Path) -> None:
    """Cancelled customer skips detail_node and knowledge_node."""
    graph = build_repairflow_graph(call_logger=CallLogger(log_dir=tmp_path), now_fn=_now)
    result = graph.invoke(
        _base_state(workflow_id="WF-CANCEL", calling_inputs=["2", "2"]),
        config={"configurable": {"thread_id": "th-cancel"}},
    )

    assert result["execution_history"] == ["calling_node", "decision_node"]
    assert result.get("detail_result") is None
    assert result["schedule_decision"].unassigned_visits[0].allocation_status == AllocationStatus.CANCELLED


def test_no_answer_workflow_skips_detail_node(tmp_path: Path) -> None:
    """No-answer customer goes straight to decision_node without detail collection."""
    graph = build_repairflow_graph(call_logger=CallLogger(log_dir=tmp_path), now_fn=_now)
    result = graph.invoke(
        _base_state(workflow_id="WF-NOANS", calling_answered=False),
        config={"configurable": {"thread_id": "th-noans"}},
    )

    assert result["execution_history"] == ["calling_node", "decision_node"]
    assert result["call_session"].call_status == CallStatus.NO_ANSWER
    assert result["schedule_decision"].unassigned_visits[0].allocation_status == AllocationStatus.NO_ANSWER


def test_rescheduling_workflow(tmp_path: Path) -> None:
    """Reschedule request collects new slot via detail_node and schedules RESCHEDULED."""
    graph = build_repairflow_graph(
        detail_extractor=_ScriptedDetailExtractor(
            [
                RepairDetails(
                    appliance_problem="AC noise",
                    address_landmark="Near Park",
                    preferred_time_slot="14:00-16:00",
                )
            ]
        ),
        call_logger=CallLogger(log_dir=tmp_path),
        now_fn=_now,
    )
    result = graph.invoke(
        _base_state(
            workflow_id="WF-RESCHED",
            calling_inputs=["2", "3"],
            customer_messages=["AC noise, near Park, 14:00-16:00 works."],
        ),
        config={"configurable": {"thread_id": "th-resched"}},
    )

    assert result["execution_history"] == ["calling_node", "detail_node", "decision_node"]
    assigned = result["schedule_decision"].technician_schedules["TECH-1"].assignments[0]
    assert assigned.allocation_status == AllocationStatus.RESCHEDULED
    assert assigned.time_slot == TimeSlot.AFTERNOON


def test_detail_collection_with_multiple_turns(tmp_path: Path) -> None:
    """Multi-turn detail messages loop through detail_node and merge details."""
    graph = build_repairflow_graph(
        detail_extractor=_ScriptedDetailExtractor(
            [
                RepairDetails(appliance_problem="AC not cooling"),
                RepairDetails(
                    address_landmark="Near Metro",
                    preferred_time_slot="11:00-13:00",
                ),
            ]
        ),
        call_logger=CallLogger(log_dir=tmp_path),
        now_fn=_now,
    )
    result = graph.invoke(
        _base_state(
            workflow_id="WF-MULTI",
            customer_messages=[
                "AC is not cooling.",
                "Near Metro, 11:00-13:00.",
            ],
        ),
        config={"configurable": {"thread_id": "th-multi"}},
    )

    assert result["execution_history"] == [
        "calling_node",
        "detail_node",
        "detail_node",
        "decision_node",
    ]
    assert result["repair_details"].appliance_problem == "AC not cooling"
    assert result["repair_details"].address_landmark == "Near Metro"
    assert result["schedule_decision"].validation_passed is True


def test_knowledge_question_answered_then_continues_detail(tmp_path: Path) -> None:
    """Customer question invokes knowledge_node, then continues to detail_node."""
    retriever = _MockRetriever(
        [RetrievedChunk(content="We accept UPI and cash.", source="faq.md", score=0.9)]
    )
    generator = _MockKnowledgeGenerator(
        KnowledgeAgentAnswer(answer="We accept UPI and cash.", is_grounded=True)
    )
    graph = build_repairflow_graph(
        detail_extractor=_ScriptedDetailExtractor(
            [
                RepairDetails(
                    appliance_problem="AC not cooling",
                    address_landmark="Near Mall",
                    preferred_time_slot="11:00-13:00",
                )
            ]
        ),
        knowledge_retriever=retriever,
        knowledge_generator=generator,
        call_logger=CallLogger(log_dir=tmp_path),
        now_fn=_now,
        similarity_threshold=0.65,
    )
    result = graph.invoke(
        _base_state(
            workflow_id="WF-KB-OK",
            customer_messages=[
                "What payment methods do you accept?",
                "AC not cooling, near Mall, 11:00-13:00.",
            ],
        ),
        config={"configurable": {"thread_id": "th-kb-ok"}},
    )

    assert result["execution_history"] == [
        "calling_node",
        "knowledge_node",
        "detail_node",
        "decision_node",
    ]
    assert result["knowledge_result"].answered is True
    assert result["knowledge_result"].sources == ["faq.md"]
    assert result["workflow_status"] == "completed"


def test_unsupported_knowledge_question_pauses_and_resumes_with_human_approval(
    tmp_path: Path,
) -> None:
    """Unsupported KB question interrupts for human review and resumes on Command."""
    mongo_db = _InMemoryMongoDB()
    retriever = _MockRetriever(
        [RetrievedChunk(content="30-day warranty.", source="faq.md", score=0.8)]
    )
    generator = _MockKnowledgeGenerator(
        KnowledgeAgentAnswer(
            answer="Extended warranty is unavailable.",
            is_grounded=False,
            escalation_reason="5-year warranty not in faq.md.",
        )
    )
    graph = build_repairflow_graph(
        knowledge_retriever=retriever,
        knowledge_generator=generator,
        mongo_db=mongo_db,
        call_logger=CallLogger(log_dir=tmp_path),
        checkpointer=MemorySaver(),
        now_fn=_now,
        similarity_threshold=0.65,
    )
    config = {"configurable": {"thread_id": "th-kb-esc"}}
    paused = graph.invoke(
        _base_state(
            workflow_id="WF-KB-ESC",
            customer_messages=["Do you offer a 5-year warranty?"],
        ),
        config=config,
    )

    assert "__interrupt__" in paused
    assert paused["__interrupt__"][0].value["source"] == "knowledge_agent"

    resumed = graph.invoke(
        Command(resume={"action": "approve_schedule", "reviewer": "lead_ops", "notes": "Approved"}),
        config=config,
    )
    assert resumed["workflow_status"] == "human_approved"
    assert resumed["human_decision"].action == HumanDecisionAction.APPROVE_SCHEDULE
    assert len(AgentDecisionLogRepository(mongo_db).find_by_visit("VIS-1")) == 1


def test_burning_smell_triggers_interrupt_and_human_rejection_resumption(
    tmp_path: Path,
) -> None:
    """Burning smell pauses for human review and handles human rejection on resume."""
    mongo_db = _InMemoryMongoDB()
    graph = build_repairflow_graph(
        detail_extractor=_ScriptedDetailExtractor(
            [
                RepairDetails(
                    appliance_problem="AC has burning smell",
                    address_landmark="Near Park",
                    preferred_time_slot="11:00-13:00",
                )
            ]
        ),
        mongo_db=mongo_db,
        call_logger=CallLogger(log_dir=tmp_path),
        checkpointer=MemorySaver(),
        now_fn=_now,
    )
    config = {"configurable": {"thread_id": "th-burn"}}
    paused = graph.invoke(
        _base_state(
            workflow_id="WF-BURN",
            customer_messages=["My AC has a burning smell!"],
        ),
        config=config,
    )

    assert "__interrupt__" in paused
    assert paused["__interrupt__"][0].value["source"] == "safety"

    resumed = graph.invoke(
        Command(resume={"action": "reject_schedule", "reviewer": "safety_ops", "notes": "Hold"}),
        config=config,
    )
    assert resumed["workflow_status"] == "human_rejected"
    assert len(HumanEscalationRepository(mongo_db).find_all()) >= 1


def test_invalid_human_decision_is_rejected(tmp_path: Path) -> None:
    """Invalid human resume payload records validation error cleanly."""
    graph = build_repairflow_graph(
        detail_extractor=_ScriptedDetailExtractor(
            [RepairDetails(appliance_problem="AC smoke")]
        ),
        call_logger=CallLogger(log_dir=tmp_path),
        now_fn=_now,
    )
    config = {"configurable": {"thread_id": "th-bad-human"}}
    paused = graph.invoke(
        _base_state(workflow_id="WF-BAD-HUMAN", customer_messages=["There is smoke!"]),
        config=config,
    )
    assert "__interrupt__" in paused

    resumed = graph.invoke(
        Command(resume={"action": "invalid_action_xyz"}),
        config=config,
    )
    assert resumed["workflow_status"] == "invalid_human_decision"
    assert any("Invalid human decision" in err for err in resumed["errors"])


def test_database_persistence_through_graph_execution(tmp_path: Path) -> None:
    """Graph execution persists call, details, and schedule to Postgres and MongoDB."""
    engine = create_db_engine("sqlite:///:memory:")
    init_db(engine)
    pg_factory = create_session_factory(engine)
    with pg_factory() as session:
        CustomerRepository(session).upsert(_customer())
        TechnicianRepository(session).upsert(_technician())
        VisitRepository(session).upsert(_visit())
        session.commit()

    mongo_db = _InMemoryMongoDB()
    persistence = PersistenceService(pg_factory, mongo_db)

    graph = build_repairflow_graph(
        detail_extractor=_ScriptedDetailExtractor(
            [
                RepairDetails(
                    appliance_problem="AC not cooling",
                    address_landmark="Near Temple",
                    preferred_time_slot="11:00-13:00",
                )
            ]
        ),
        persistence_service=persistence,
        call_logger=CallLogger(log_dir=tmp_path),
        now_fn=_now,
    )
    result = graph.invoke(
        _base_state(
            workflow_id="WF-DB",
            customer_messages=["AC not cooling, near Temple, 11:00-13:00."],
        ),
        config={"configurable": {"thread_id": "th-db"}},
    )

    assert result["workflow_status"] == "completed"
    assert all(p["fully_persisted"] for p in result["persistence_outcomes"])
    with pg_factory() as session:
        assert len(FinalScheduleRepository(session).list_by_date(TARGET_DATE)) == 1
    assert len(CallTranscriptRepository(mongo_db).find_by_customer("CUST-1")) == 1
    assert len(ExtractedDetailsRepository(mongo_db).find_by_visit("VIS-1")) == 1
    assert len(AgentDecisionLogRepository(mongo_db).find_by_visit("VIS-1")) == 1


def test_llm_api_failure_triggers_human_handoff(tmp_path: Path) -> None:
    """LLM/API failure in DetailAgent routes safely to human_escalation_node."""
    graph = build_repairflow_graph(
        detail_extractor=_ScriptedDetailExtractor([RuntimeError("Gemini 503")]),
        call_logger=CallLogger(log_dir=tmp_path),
        now_fn=_now,
    )
    config = {"configurable": {"thread_id": "th-llm-fail"}}
    paused = graph.invoke(
        _base_state(workflow_id="WF-FAIL", customer_messages=["AC is broken."]),
        config=config,
    )

    assert "__interrupt__" in paused
    assert any("Gemini 503" in err for err in paused["errors"])


def test_full_daily_schedule_10_visits_3_techs_4_waiting_list(tmp_path: Path) -> None:
    """Decision node receives all 10 visits, 3 techs, and 4 waiting-list entries."""
    datasets = load_all_datasets(service_date=date(2026, 12, 30))
    # Confirm VIS-002 (washing_machine), VIS-004 (television), VIS-001 (AC via calling)
    # VIS-007 is already cancelled in visits.json
    # Wait: CUST-001 is also in datasets.customers[0] and VIS-001 in datasets.visits[0]
    # Verify deduplication works without raising duplicate visit/customer errors.
    graph = build_repairflow_graph(
        detail_extractor=_ScriptedDetailExtractor(
            [
                RepairDetails(
                    appliance_problem="AC not cooling",
                    address_landmark="Near Hanuman temple",
                    preferred_time_slot="11:00-13:00",
                )
            ]
        ),
        call_logger=CallLogger(log_dir=tmp_path),
        now_fn=_now,
    )
    from app.schemas import CustomerInteractionInput

    initial_interactions = {
        "CUST-101": CustomerInteractionInput(
            customer_id="CUST-101",
            appliance_type=ApplianceType.AIR_CONDITIONER,
            requested_slot=TimeSlot.EVENING_LATE,
        )
    }

    state = _base_state(
        workflow_id="WF-FULL-DAY",
        customer_messages=["AC not cooling, near Hanuman temple, 11:00-13:00."],
    )
    state["customer"] = datasets.customers[0]
    state["visit"] = datasets.visits[0]
    state["customer_id"] = datasets.customers[0].customer_id
    state["visit_id"] = datasets.visits[0].visit_id
    state["customers"] = datasets.customers
    state["visits"] = datasets.visits
    state["technicians"] = datasets.technicians
    state["waiting_list"] = datasets.waiting_list
    state["interactions"] = initial_interactions

    # Run until decision_node (which will route to human_escalation_node due to
    # unresolved pending visits in visits.json; we inspect schedule_decision on state!)
    config = {"configurable": {"thread_id": "th-full-day"}}
    result = graph.invoke(state, config=config)

    decision = result["schedule_decision"]
    assert decision is not None
    assert decision.validation_passed is True
    # Multiple technicians considered (TECH-001, TECH-002, TECH-003)
    assert set(decision.technician_schedules.keys()) == {"TECH-001", "TECH-002", "TECH-003"}
    # Cancelled VIS-007 is recorded as CANCELLED
    cancelled = [u for u in decision.unassigned_visits if u.visit_id == "VIS-007"]
    assert len(cancelled) == 1
    assert cancelled[0].allocation_status == AllocationStatus.CANCELLED
    # Waiting list processed across all 4 entries
    assert len(decision.waiting_list_outcomes) == 4
    # Multi-technician assignments (VIS-001, VIS-002, VIS-004, plus waiting CUST-101)
    total_assigned = sum(
        len(s.assignments) for s in decision.technician_schedules.values()
    )
    assert total_assigned >= 3


def test_human_escalation_and_decision_mongodb_failures_are_exposed(
    tmp_path: Path,
) -> None:
    """MongoDB failures during escalation and resumption are captured and exposed."""
    mongo_db = _InMemoryMongoDB()
    mongo_db["human_escalations"].fail_on_insert = True
    mongo_db["agent_decision_logs"].fail_on_insert = True

    graph = build_repairflow_graph(
        detail_extractor=_ScriptedDetailExtractor(
            [RepairDetails(appliance_problem="AC has burning smell")]
        ),
        mongo_db=mongo_db,
        call_logger=CallLogger(log_dir=tmp_path),
        checkpointer=MemorySaver(),
        now_fn=_now,
    )
    config = {"configurable": {"thread_id": "th-mongo-fail"}}
    paused = graph.invoke(
        _base_state(
            workflow_id="WF-MONGO-FAIL",
            customer_messages=["My AC has a burning smell!"],
        ),
        config=config,
    )

    assert "__interrupt__" in paused
    intr_val = paused["__interrupt__"][0].value
    assert "burning smell" in intr_val["reason"]
    assert any("human_escalation" in err for err in intr_val["persistence_errors"])

    resumed = graph.invoke(
        Command(resume={"action": "needs_follow_up", "reviewer": "ops_lead", "notes": "Follow up"}),
        config=config,
    )
    assert resumed["workflow_status"] == "needs_follow_up"
    assert resumed["human_decision"].action == HumanDecisionAction.NEEDS_FOLLOW_UP
    assert any("human_escalation persistence failed" in e for e in resumed["errors"])
    assert any("human_decision logging failed" in e for e in resumed["errors"])
    failed_stages = [
        p for p in resumed["persistence_outcomes"] if p["mongo_ok"] is False
    ]
    assert {p["stage"] for p in failed_stages} == {"human_escalation", "human_decision"}


def test_langsmith_configuration_and_missing_credentials(monkeypatch) -> None:
    """Verify standardized LANGSMITH_* settings, setdefault behavior, and missing key."""
    for var in (
        "LANGSMITH_TRACING",
        "LANGSMITH_API_KEY",
        "LANGSMITH_PROJECT",
        "LANGSMITH_ENDPOINT",
    ):
        monkeypatch.delenv(var, raising=False)

    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGSMITH_API_KEY", "")
    monkeypatch.setenv("LANGSMITH_PROJECT", "repairflow-ai")
    monkeypatch.setenv("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com")

    cfg_missing = get_settings()
    assert cfg_missing.langsmith_tracing is True
    assert cfg_missing.langsmith_project == "repairflow-ai"
    assert configure_langsmith_env(cfg_missing) is False

    # With a valid key, configure_langsmith_env sets defaults without overwriting existing env
    monkeypatch.setenv("LANGSMITH_API_KEY", "test_key_placeholder")
    cfg_valid = get_settings()
    monkeypatch.delenv("LANGSMITH_TRACING", raising=False)
    monkeypatch.setenv("LANGSMITH_PROJECT", "existing-custom-project")

    assert configure_langsmith_env(cfg_valid) is True
    import os

    assert os.environ["LANGSMITH_TRACING"] == "true"
    assert os.environ["LANGSMITH_PROJECT"] == "existing-custom-project"
    assert os.environ["LANGSMITH_ENDPOINT"] == "https://api.smith.langchain.com"


def test_langsmith_diagnostic_never_exposes_full_key(monkeypatch) -> None:
    """Diagnostic report exposes only key prefix, endpoint, project, and flags."""
    from app.services import diagnose_langsmith_config

    secret = "lsv2_sk_super_secret_token_value_12345"
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGSMITH_API_KEY", secret)
    monkeypatch.setenv("LANGSMITH_PROJECT", "repairflow-ai")
    monkeypatch.setenv("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com")
    monkeypatch.delenv("LANGSMITH_WORKSPACE_ID", raising=False)
    monkeypatch.delenv("LANGCHAIN_API_KEY", raising=False)

    report = diagnose_langsmith_config(get_settings())
    assert report.credential_prefix == "lsv2_sk_"
    assert secret not in str(report)
    assert report.endpoint == "https://api.smith.langchain.com"
    assert report.project_name == "repairflow-ai"
    assert report.workspace_id_configured is False
    assert report.tracing_enabled is True
    assert report.legacy_langchain_vars_present is False


def test_visit_status_synchronized_and_human_approval_with_unresolved_cases(
    tmp_path: Path,
) -> None:
    """Verify visit status sync after CallingAgent and unresolved-cases human status."""
    datasets = load_all_datasets(service_date=date(2026, 12, 30))
    graph = build_repairflow_graph(
        detail_extractor=_ScriptedDetailExtractor(
            [
                RepairDetails(
                    appliance_problem="AC not cooling",
                    address_landmark="Near Hanuman temple",
                    preferred_time_slot="11:00-13:00",
                )
            ]
        ),
        call_logger=CallLogger(log_dir=tmp_path),
        checkpointer=MemorySaver(),
        now_fn=_now,
    )

    state = _base_state(
        workflow_id="WF-SYNC-CHECK",
        customer_messages=["AC not cooling, near Hanuman temple, 11:00-13:00."],
    )
    state["customer"] = datasets.customers[0]
    state["visit"] = datasets.visits[0]
    state["customer_id"] = datasets.customers[0].customer_id
    state["visit_id"] = datasets.visits[0].visit_id
    state["customers"] = datasets.customers
    state["visits"] = datasets.visits
    state["technicians"] = datasets.technicians
    state["waiting_list"] = datasets.waiting_list

    config = {"configurable": {"thread_id": "th-sync-unresolved"}}
    paused = graph.invoke(state, config=config)

    # CallingAgent confirmed VIS-001 -> visit must be synchronized
    assert paused["visit"].confirmation_status == ConfirmationStatus.CONFIRMED
    assert paused["visit"].booking_status == BookingStatus.CONFIRMED
    assert "__interrupt__" in paused
    assert paused["execution_history"] == ["calling_node", "detail_node", "decision_node"]

    # Approving schedule when unresolved visits/waiting list remain must not mark 'human_approved'
    resumed = graph.invoke(
        Command(resume={"action": "approve_schedule", "reviewer": "ops_lead"}),
        config=config,
    )
    assert resumed["workflow_status"] == "human_approved_with_unresolved_cases"
    assert resumed["human_escalation_required"] is True
    assert resumed["execution_history"] == [
        "calling_node",
        "detail_node",
        "decision_node",
        "human_escalation_node",
    ]


@pytest.mark.parametrize(
    ("action", "expected_status", "expected_escalation_flag"),
    [
        ("approve_schedule", "human_approved", False),
        ("reject_schedule", "human_rejected", False),
        ("request_more_info", "awaiting_more_info", True),
        ("manual_reschedule", "manual_rescheduled", False),
        ("needs_follow_up", "needs_follow_up", True),
    ],
)
def test_all_human_decision_actions_supported(
    tmp_path: Path,
    action: str,
    expected_status: str,
    expected_escalation_flag: bool,
) -> None:
    """Every supported HumanDecisionAction transitions state cleanly."""
    graph = build_repairflow_graph(
        detail_extractor=_ScriptedDetailExtractor(
            [RepairDetails(appliance_problem="AC has burning smell")]
        ),
        call_logger=CallLogger(log_dir=tmp_path),
        checkpointer=MemorySaver(),
        now_fn=_now,
    )
    config = {"configurable": {"thread_id": f"th-action-{action}"}}
    paused = graph.invoke(
        _base_state(
            workflow_id=f"WF-{action}",
            customer_messages=["My AC has a burning smell!"],
        ),
        config=config,
    )
    assert "__interrupt__" in paused

    payload: dict[str, Any] = {"action": action, "reviewer": "ops_reviewer"}
    if action == "manual_reschedule":
        payload["manual_slot"] = "16:00-18:00"

    resumed = graph.invoke(Command(resume=payload), config=config)
    assert resumed["workflow_status"] == expected_status
    assert resumed["human_escalation_required"] is expected_escalation_flag


def test_confirmation_sync_across_state_and_postgres(tmp_path: Path) -> None:
    """Confirming in CallingAgent synchronizes Visit, DecisionAgent, and Postgres."""
    engine = create_db_engine("sqlite:///:memory:")
    init_db(engine)
    pg_factory = create_session_factory(engine)
    with pg_factory() as session:
        CustomerRepository(session).upsert(_customer())
        TechnicianRepository(session).upsert(_technician())
        VisitRepository(session).upsert(_visit())
        session.commit()

    persistence = PersistenceService(pg_factory, _InMemoryMongoDB())
    graph = build_repairflow_graph(
        detail_extractor=_ScriptedDetailExtractor(
            [
                RepairDetails(
                    appliance_problem="AC not cooling",
                    address_landmark="Near Temple",
                    preferred_time_slot="11:00-13:00",
                )
            ]
        ),
        persistence_service=persistence,
        call_logger=CallLogger(log_dir=tmp_path),
        now_fn=_now,
    )
    result = graph.invoke(
        _base_state(
            workflow_id="WF-PG-SYNC",
            customer_messages=["AC not cooling, near Temple, 11:00-13:00."],
        ),
        config={"configurable": {"thread_id": "th-pg-sync"}},
    )

    assert result["visit"].confirmation_status == ConfirmationStatus.CONFIRMED
    assert result["visit"].booking_status == BookingStatus.CONFIRMED
    with pg_factory() as session:
        db_visit = VisitRepository(session).get("VIS-1")
        assert db_visit is not None
        assert db_visit.confirmation_status == ConfirmationStatus.CONFIRMED
        assert db_visit.booking_status == BookingStatus.CONFIRMED


def test_assignment_edge_press_7_and_confirm_then_not_home(tmp_path: Path) -> None:
    """Cover 'customer presses 7' and 'presses 1 then says not home' in LangGraph."""
    # 1. Customer presses 7 three times -> CallingAgent fails -> human escalation
    graph_7 = build_repairflow_graph(
        call_logger=CallLogger(log_dir=tmp_path),
        now_fn=_now,
    )
    paused_7 = graph_7.invoke(
        _base_state(workflow_id="WF-PRESS-7", calling_inputs=["7", "7", "7"]),
        config={"configurable": {"thread_id": "th-press-7"}},
    )
    assert paused_7["call_session"].call_status == CallStatus.FAILED
    assert "__interrupt__" in paused_7

    # 2. Customer presses 1 (confirm), then says 'Actually, I will not be home.'
    graph_rev = build_repairflow_graph(
        detail_extractor=_ScriptedDetailExtractor(
            [
                RepairDetails(
                    appliance_problem="AC not cooling",
                    address_landmark="Near Metro",
                    preferred_time_slot="14:00-16:00",
                    intent_revision=CustomerChoice.RESCHEDULE,
                    revision_reason="Customer will not be home tomorrow.",
                )
            ]
        ),
        call_logger=CallLogger(log_dir=tmp_path),
        now_fn=_now,
    )
    res_rev = graph_rev.invoke(
        _base_state(
            workflow_id="WF-NOT-HOME",
            calling_inputs=["2", "1"],
            customer_messages=["AC not cooling, near Metro, 14:00-16:00. Actually, I will not be home."],
        ),
        config={"configurable": {"thread_id": "th-not-home"}},
    )
    assert res_rev["visit"].booking_status == BookingStatus.RESCHEDULED
    assert res_rev["visit"].confirmation_status == ConfirmationStatus.RESCHEDULE_REQUESTED
    assigned = res_rev["schedule_decision"].technician_schedules["TECH-1"].assignments[0]
    assert assigned.allocation_status == AllocationStatus.RESCHEDULED
