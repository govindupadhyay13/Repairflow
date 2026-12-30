"""Automated tests for FIFO waiting-list backfill workflow and persistence."""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from app.db import create_db_engine, create_session_factory, init_db
from app.orchestration import build_repairflow_graph
from app.repositories import (
    BackfillRepository,
    CustomerRepository,
    FinalScheduleRepository,
    TechnicianRepository,
    VisitRepository,
    WaitingListRepository,
)
from app.schemas import (
    AllocationStatus,
    ApplianceType,
    BackfillOutcomeStatus,
    BookingStatus,
    ConfirmationStatus,
    ContactPreferences,
    Customer,
    Location,
    RepairDetails,
    Technician,
    TimeSlot,
    Visit,
    WaitingListEntry,
    WaitingListStatus,
    Weekday,
    WorkingHours,
)
from app.services import CallLogger, PersistenceService

IST = ZoneInfo("Asia/Kolkata")
TARGET_DATE = date(2026, 12, 31)


class _InMemoryCollection:
    def __init__(self) -> None:
        self.docs: list[dict[str, Any]] = []

    def insert_one(self, doc: dict[str, Any]) -> None:
        self.docs.append(dict(doc))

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
    def __init__(self) -> None:
        self._cols: dict[str, _InMemoryCollection] = {}

    def __getitem__(self, name: str) -> _InMemoryCollection:
        return self._cols.setdefault(name, _InMemoryCollection())


class _ScriptedExtractor:
    def __init__(self, responses: list[RepairDetails]) -> None:
        self._responses = list(responses)

    def extract(self, **kwargs) -> RepairDetails:
        return self._responses.pop(0)


def _now() -> datetime:
    return datetime(2026, 12, 30, 10, 0, tzinfo=IST)


def _orig_customer() -> Customer:
    return Customer(
        customer_id="CUST-001",
        name="Aarav Sharma",
        phone="+919811234501",
        location=Location(address="Indiranagar, Bengaluru", latitude=12.9784, longitude=77.6408),
        contact_preferences=ContactPreferences(preferred_call_window="09:00-11:00"),
    )


def _orig_visit(slot: TimeSlot = TimeSlot.MORNING_LATE) -> Visit:
    return Visit(
        visit_id="VIS-001",
        customer_id="CUST-001",
        appointment_date=TARGET_DATE,
        preferred_slot=slot,
        technician_id=None,
        appliance_type=ApplianceType.AIR_CONDITIONER,
        booking_status=BookingStatus.SCHEDULED,
        confirmation_status=ConfirmationStatus.PENDING,
    )


def _techs() -> list[Technician]:
    return [
        Technician(
            technician_id="TECH-001",
            name="Rajesh Kumar",
            base_location=Location(address="Indiranagar, Bengaluru", latitude=12.9716, longitude=77.6412),
            skills=[ApplianceType.AIR_CONDITIONER, ApplianceType.REFRIGERATOR],
            available_slots=[TimeSlot.MORNING_LATE, TimeSlot.EVENING_LATE],
            working_hours=WorkingHours(
                start_time="09:00",
                end_time="20:00",
                working_days=[Weekday.MON, Weekday.TUE, Weekday.WED, Weekday.THU, Weekday.FRI],
            ),
        )
    ]


def _waiting_entries(count: int = 2) -> list[WaitingListEntry]:
    return [
        WaitingListEntry(
            customer_id=f"CUST-10{i}",
            name=f"Wait Customer {i}",
            phone=f"+91982011122{i}",
            location=Location(address="Indiranagar, Bengaluru", latitude=12.974, longitude=77.641),
            queue_position=i,
            waiting_status=WaitingListStatus.WAITING,
        )
        for i in range(1, count + 1)
    ]


def _base_state(
    *,
    calling_answered: bool = True,
    calling_inputs: list[str] | None = None,
    waiting_list: list[WaitingListEntry] | None = None,
    backfill_inputs: dict[str, dict[str, Any]] | None = None,
    customers: list[Customer] | None = None,
    technicians: list[Technician] | None = None,
) -> dict[str, Any]:
    orig_c = _orig_customer()
    orig_v = _orig_visit()
    return {
        "workflow_id": "WF-BF",
        "call_id": "CALL-ORIG-1",
        "customer_id": orig_c.customer_id,
        "visit_id": orig_v.visit_id,
        "customer": orig_c,
        "visit": orig_v,
        "customers": customers or [orig_c],
        "visits": [orig_v],
        "technicians": technicians if technicians is not None else _techs(),
        "waiting_list": waiting_list if waiting_list is not None else _waiting_entries(2),
        "interactions": {},
        "appointment_date": TARGET_DATE,
        "calling_answered": calling_answered,
        "calling_inputs": calling_inputs or ["2", "2"],  # English -> Cancel
        "customer_messages": [],
        "message_cursor": 0,
        "allow_no_answer_backfill": True,
        "backfill_inputs": backfill_inputs or {},
        "conversation_history": [],
        "backfill_attempts": [],
        "errors": [],
        "execution_history": [],
        "persistence_outcomes": [],
    }


def _setup_db():
    engine = create_db_engine("sqlite:///:memory:")
    init_db(engine)
    factory = create_session_factory(engine)
    with factory() as session:
        CustomerRepository(session).upsert(_orig_customer())
        for wl in _waiting_entries(4):
            CustomerRepository(session).upsert(
                Customer(
                    customer_id=wl.customer_id,
                    name=wl.name,
                    phone=wl.phone,
                    location=wl.location,
                )
            )
            WaitingListRepository(session).upsert(wl)
        for t in _techs():
            TechnicianRepository(session).upsert(t)
        VisitRepository(session).upsert(_orig_visit())
        session.commit()
    return factory, _InMemoryMongoDB()


def test_original_declines_first_waiting_accepts_and_persists(tmp_path: Path) -> None:
    """1, 12, 13, 14: Cancel triggers backfill; 1st waiting customer scheduled & persisted."""
    pg_factory, mongo_db = _setup_db()
    persistence = PersistenceService(pg_factory, mongo_db)
    extractor = _ScriptedExtractor(
        [
            RepairDetails(
                appliance_type=ApplianceType.AIR_CONDITIONER,
                appliance_problem="AC not cooling",
                address_landmark="Near Hanuman temple",
                preferred_time_slot="11:00-13:00",
                available_on_appointment_date=True,
            )
        ]
    )
    graph = build_repairflow_graph(
        detail_extractor=extractor,
        persistence_service=persistence,
        call_logger=CallLogger(log_dir=tmp_path),
        now_fn=_now,
    )
    wl = _waiting_entries(2)
    result = graph.invoke(
        _base_state(
            waiting_list=wl,
            backfill_inputs={
                "CUST-101": {
                    "answered": True,
                    "ivr_inputs": ["2", "1"],
                    "detail_messages": ["AC not cooling, near Hanuman temple, 11:00-13:00 works."],
                }
            },
        ),
        config={"configurable": {"thread_id": "bf-1"}},
    )

    bf = result["backfill_result"]
    assert bf.status == BackfillOutcomeStatus.REPLACEMENT_SCHEDULED
    assert bf.replacement_visit is not None
    assert bf.replacement_visit.replaces_visit_id == "VIS-001"
    assert bf.replacement_visit.visit_id != "VIS-001"
    assert wl[0].waiting_status == WaitingListStatus.SCHEDULED
    assert result["schedule_decision"].validation_passed is True

    with pg_factory() as session:
        # Original visit preserved
        assert VisitRepository(session).get("VIS-001") is not None
        rep = VisitRepository(session).get(bf.replacement_visit.visit_id)
        assert rep is not None
        assert rep.replaces_visit_id == "VIS-001"
        assert len(FinalScheduleRepository(session).list_by_date(TARGET_DATE)) == 1


def test_original_no_answer_triggers_backfill_without_marking_cancelled(
    tmp_path: Path,
) -> None:
    """2: No-answer keeps original visit non-cancelled and triggers backfill."""
    extractor = _ScriptedExtractor(
        [
            RepairDetails(
                appliance_type=ApplianceType.REFRIGERATOR,
                appliance_problem="Fridge not cooling",
                address_landmark="Near Park",
                preferred_time_slot="11:00-13:00",
                available_on_appointment_date=True,
            )
        ]
    )
    graph = build_repairflow_graph(
        detail_extractor=extractor,
        call_logger=CallLogger(log_dir=tmp_path),
        now_fn=_now,
    )
    result = graph.invoke(
        _base_state(
            calling_answered=False,
            backfill_inputs={
                "CUST-101": {
                    "answered": True,
                    "ivr_inputs": ["2", "1"],
                    "detail_messages": ["Fridge not cooling, near Park, 11:00-13:00."],
                }
            },
        ),
        config={"configurable": {"thread_id": "bf-noans"}},
    )

    assert result["visit"].booking_status == BookingStatus.SCHEDULED
    assert result["visit"].confirmation_status == ConfirmationStatus.UNREACHABLE
    assert result["backfill_result"].status == BackfillOutcomeStatus.REPLACEMENT_SCHEDULED


def test_first_declines_second_accepts(tmp_path: Path) -> None:
    """3: First waiting customer declines, second accepts and gets scheduled."""
    extractor = _ScriptedExtractor(
        [
            RepairDetails(
                appliance_type=ApplianceType.AIR_CONDITIONER,
                appliance_problem="AC water leak",
                address_landmark="Near Metro",
                preferred_time_slot="11:00-13:00",
                available_on_appointment_date=True,
            )
        ]
    )
    graph = build_repairflow_graph(
        detail_extractor=extractor,
        call_logger=CallLogger(log_dir=tmp_path),
        now_fn=_now,
    )
    result = graph.invoke(
        _base_state(
            backfill_inputs={
                "CUST-101": {"answered": True, "ivr_inputs": ["2", "2"]},
                "CUST-102": {
                    "answered": True,
                    "ivr_inputs": ["1", "1"],
                    "detail_messages": ["AC water leak, near Metro, 11:00-13:00."],
                },
            }
        ),
        config={"configurable": {"thread_id": "bf-2nd"}},
    )

    bf = result["backfill_result"]
    assert bf.status == BackfillOutcomeStatus.REPLACEMENT_SCHEDULED
    assert bf.replacement_visit.customer_id == "CUST-102"
    assert bf.attempts[0].outcome == "declined"
    assert bf.attempts[1].outcome == "scheduled"


def test_first_no_answer_contacts_next_customer(tmp_path: Path) -> None:
    """4: First waiting customer does not answer; second customer is contacted."""
    extractor = _ScriptedExtractor(
        [
            RepairDetails(
                appliance_type=ApplianceType.AIR_CONDITIONER,
                appliance_problem="AC noisy",
                address_landmark="Near Mall",
                preferred_time_slot="11:00-13:00",
                available_on_appointment_date=True,
            )
        ]
    )
    graph = build_repairflow_graph(
        detail_extractor=extractor,
        call_logger=CallLogger(log_dir=tmp_path),
        now_fn=_now,
    )
    result = graph.invoke(
        _base_state(
            backfill_inputs={
                "CUST-101": {"answered": False},
                "CUST-102": {
                    "answered": True,
                    "ivr_inputs": ["2", "1"],
                    "detail_messages": ["AC noisy, near Mall, 11:00-13:00."],
                },
            }
        ),
        config={"configurable": {"thread_id": "bf-1noans"}},
    )

    bf = result["backfill_result"]
    assert bf.status == BackfillOutcomeStatus.REPLACEMENT_SCHEDULED
    assert bf.attempts[0].outcome == "no_answer"
    assert bf.replacement_visit.customer_id == "CUST-102"


def test_incomplete_repair_details_returns_pending_details(tmp_path: Path) -> None:
    """5: Customer accepts but supplies incomplete repair details -> PENDING_DETAILS."""
    extractor = _ScriptedExtractor(
        [RepairDetails(appliance_problem="AC not cooling", address_landmark=None)]
    )
    graph = build_repairflow_graph(
        detail_extractor=extractor,
        call_logger=CallLogger(log_dir=tmp_path),
        now_fn=_now,
    )
    result = graph.invoke(
        _base_state(
            waiting_list=_waiting_entries(1),
            backfill_inputs={
                "CUST-101": {
                    "answered": True,
                    "ivr_inputs": ["2", "1"],
                    "detail_messages": ["AC not cooling."],
                }
            },
        ),
        config={"configurable": {"thread_id": "bf-incomplete"}},
    )

    bf = result["backfill_result"]
    assert bf.status == BackfillOutcomeStatus.PENDING_DETAILS
    assert bf.attempts[0].outcome == "incomplete_details"


def test_ambiguous_preferred_time_returns_pending_details(tmp_path: Path) -> None:
    """6: Customer provides ambiguous preferred time -> ambiguous_time / PENDING_DETAILS."""
    extractor = _ScriptedExtractor(
        [
            RepairDetails(
                appliance_type=ApplianceType.AIR_CONDITIONER,
                appliance_problem="AC not cooling",
                address_landmark="Near Temple",
                preferred_time_slot=None,
                needs_clarification=True,
                missing_fields=["preferred_time_slot"],
                clarification_reason="Ambiguous time 'sometime after lunch'.",
            )
        ]
    )
    graph = build_repairflow_graph(
        detail_extractor=extractor,
        call_logger=CallLogger(log_dir=tmp_path),
        now_fn=_now,
    )
    result = graph.invoke(
        _base_state(
            waiting_list=_waiting_entries(1),
            backfill_inputs={
                "CUST-101": {
                    "answered": True,
                    "ivr_inputs": ["2", "1"],
                    "detail_messages": ["AC not cooling, near temple, sometime after lunch."],
                }
            },
        ),
        config={"configurable": {"thread_id": "bf-ambig"}},
    )

    bf = result["backfill_result"]
    assert bf.status == BackfillOutcomeStatus.PENDING_DETAILS
    assert bf.attempts[0].outcome == "ambiguous_time"


def test_no_technician_with_required_skill(tmp_path: Path) -> None:
    """7: No technician has required skill -> no_eligible_technician / exhausted."""
    extractor = _ScriptedExtractor(
        [
            RepairDetails(
                appliance_type=ApplianceType.DISHWASHER,
                appliance_problem="Dishwasher not draining",
                address_landmark="Near Bank",
                preferred_time_slot="11:00-13:00",
                available_on_appointment_date=True,
            )
        ]
    )
    graph = build_repairflow_graph(
        detail_extractor=extractor,
        call_logger=CallLogger(log_dir=tmp_path),
        now_fn=_now,
    )
    result = graph.invoke(
        _base_state(
            waiting_list=_waiting_entries(1),
            backfill_inputs={
                "CUST-101": {
                    "answered": True,
                    "ivr_inputs": ["2", "1"],
                    "detail_messages": ["Dishwasher not draining, near Bank, 11:00-13:00."],
                }
            },
        ),
        config={"configurable": {"thread_id": "bf-noskill"}},
    )

    bf = result["backfill_result"]
    assert bf.status == BackfillOutcomeStatus.WAITING_LIST_EXHAUSTED
    assert bf.attempts[0].outcome == "no_eligible_technician"


def test_preferred_slot_unavailable_before_allocation(tmp_path: Path) -> None:
    """8: Requested slot unavailable for skilled technician -> slot_unavailable."""
    extractor = _ScriptedExtractor(
        [
            RepairDetails(
                appliance_type=ApplianceType.AIR_CONDITIONER,
                appliance_problem="AC issue",
                address_landmark="Near Park",
                preferred_time_slot="14:00-16:00",  # TECH-001 lacks AFTERNOON
                available_on_appointment_date=True,
            )
        ]
    )
    graph = build_repairflow_graph(
        detail_extractor=extractor,
        call_logger=CallLogger(log_dir=tmp_path),
        now_fn=_now,
    )
    result = graph.invoke(
        _base_state(
            waiting_list=_waiting_entries(1),
            backfill_inputs={
                "CUST-101": {
                    "answered": True,
                    "ivr_inputs": ["2", "1"],
                    "detail_messages": ["AC issue, near Park, 14:00-16:00."],
                }
            },
        ),
        config={"configurable": {"thread_id": "bf-unavail"}},
    )

    bf = result["backfill_result"]
    assert bf.status == BackfillOutcomeStatus.WAITING_LIST_EXHAUSTED
    assert bf.attempts[0].outcome == "slot_unavailable"


def test_all_waiting_list_decline_or_no_answer(tmp_path: Path) -> None:
    """9: All waiting-list customers decline or no-answer -> WAITING_LIST_EXHAUSTED."""
    graph = build_repairflow_graph(call_logger=CallLogger(log_dir=tmp_path), now_fn=_now)
    result = graph.invoke(
        _base_state(
            waiting_list=_waiting_entries(4),
            backfill_inputs={
                "CUST-101": {"answered": True, "ivr_inputs": ["2", "2"]},
                "CUST-102": {"answered": False},
                "CUST-103": {"answered": True, "ivr_inputs": ["1", "2"]},
                "CUST-104": {"answered": False},
            },
        ),
        config={"configurable": {"thread_id": "bf-all-decline"}},
    )

    bf = result["backfill_result"]
    assert bf.status == BackfillOutcomeStatus.WAITING_LIST_EXHAUSTED
    assert len(bf.attempts) == 4


def test_waiting_list_customer_opted_out_is_skipped(tmp_path: Path) -> None:
    """10: Waiting-list customer with voice_call_opt_out=True is not dialed."""
    wl = _waiting_entries(1)
    opted_out_cust = Customer(
        customer_id="CUST-101",
        name="Wait Customer 1",
        phone="+919820111221",
        location=wl[0].location,
        contact_preferences=ContactPreferences(voice_call_opt_out=True),
    )
    graph = build_repairflow_graph(call_logger=CallLogger(log_dir=tmp_path), now_fn=_now)
    result = graph.invoke(
        _base_state(
            waiting_list=wl,
            customers=[_orig_customer(), opted_out_cust],
            backfill_inputs={"CUST-101": {"answered": True, "ivr_inputs": ["2", "1"]}},
        ),
        config={"configurable": {"thread_id": "bf-optout"}},
    )

    bf = result["backfill_result"]
    assert bf.status == BackfillOutcomeStatus.WAITING_LIST_EXHAUSTED
    assert bf.attempts[0].outcome == "skipped_opt_out"


def test_duplicate_backfill_attempts_prevented(tmp_path: Path) -> None:
    """11: Duplicate backfill for an already-replaced visit does not create duplicates."""
    pg_factory, mongo_db = _setup_db()
    persistence = PersistenceService(pg_factory, mongo_db)
    extractor = _ScriptedExtractor(
        [
            RepairDetails(
                appliance_type=ApplianceType.AIR_CONDITIONER,
                appliance_problem="AC not cooling",
                address_landmark="Near Temple",
                preferred_time_slot="11:00-13:00",
                available_on_appointment_date=True,
            )
        ]
    )
    graph = build_repairflow_graph(
        detail_extractor=extractor,
        persistence_service=persistence,
        call_logger=CallLogger(log_dir=tmp_path),
        now_fn=_now,
    )
    wl = _waiting_entries(2)
    state = _base_state(
        waiting_list=wl,
        backfill_inputs={
            "CUST-101": {
                "answered": True,
                "ivr_inputs": ["2", "1"],
                "detail_messages": ["AC not cooling, near Temple, 11:00-13:00."],
            }
        },
    )
    first = graph.invoke(state, config={"configurable": {"thread_id": "bf-dup-1"}})
    assert first["backfill_result"].status == BackfillOutcomeStatus.REPLACEMENT_SCHEDULED

    # Second run against same DB must reject duplicate replacement
    second = graph.invoke(state, config={"configurable": {"thread_id": "bf-dup-2"}})
    assert second["backfill_result"].status == BackfillOutcomeStatus.BACKFILL_FAILED
    with pg_factory() as session:
        assert BackfillRepository(session).has_replacement_for_visit("VIS-001") is True
        assert len(FinalScheduleRepository(session).list_by_date(TARGET_DATE)) == 1


def test_invalid_ivr_keys_produce_invalid_input_and_retry(tmp_path: Path) -> None:
    """Invalid IVR keys must not be treated as declines and must use bounded retries."""
    pg_factory, mongo_db = _setup_db()
    persistence = PersistenceService(pg_factory, mongo_db)
    extractor = _ScriptedExtractor(
        [
            RepairDetails(
                appliance_type=ApplianceType.AIR_CONDITIONER,
                appliance_problem="AC not cooling",
                address_landmark="Near Temple",
                preferred_time_slot="11:00-13:00",
                available_on_appointment_date=True,
            )
        ]
    )
    graph = build_repairflow_graph(
        detail_extractor=extractor,
        persistence_service=persistence,
        call_logger=CallLogger(log_dir=tmp_path),
        now_fn=_now,
    )
    wl = _waiting_entries(3)
    state = _base_state(
        waiting_list=wl,
        backfill_inputs={
            # 3 invalid keys during language selection -> invalid_input (NOT declined)
            "CUST-101": {"answered": True, "ivr_inputs": ["9", "8", "7"]},
            # Valid language, then 3 invalid keys during availability -> invalid_input
            "CUST-102": {"answered": True, "ivr_inputs": ["2", "9", "8", "7"]},
            # Valid language, accepts -> scheduled
            "CUST-103": {
                "answered": True,
                "ivr_inputs": ["2", "1"],
                "detail_messages": ["AC not cooling, near Temple, 11:00-13:00."],
            },
        },
    )
    result = graph.invoke(state, config={"configurable": {"thread_id": "bf-invalid-ivr"}})
    bf = result["backfill_result"]
    assert bf.status == BackfillOutcomeStatus.REPLACEMENT_SCHEDULED
    assert [a.outcome for a in bf.attempts] == [
        "invalid_input",
        "invalid_input",
        "scheduled",
    ]
    assert bf.replacement_visit is not None
    assert bf.replacement_visit.customer_id == "CUST-103"


def test_invalid_ivr_availability_recovers_on_valid_retry(tmp_path: Path) -> None:
    """A single invalid key before pressing 1 recovers within max_invalid_attempts=3."""
    pg_factory, mongo_db = _setup_db()
    persistence = PersistenceService(pg_factory, mongo_db)
    extractor = _ScriptedExtractor(
        [
            RepairDetails(
                appliance_type=ApplianceType.AIR_CONDITIONER,
                appliance_problem="AC not cooling",
                address_landmark="Near Temple",
                preferred_time_slot="11:00-13:00",
                available_on_appointment_date=True,
            )
        ]
    )
    graph = build_repairflow_graph(
        detail_extractor=extractor,
        persistence_service=persistence,
        call_logger=CallLogger(log_dir=tmp_path),
        now_fn=_now,
    )
    state = _base_state(
        waiting_list=_waiting_entries(1),
        backfill_inputs={
            "CUST-101": {
                "answered": True,
                "ivr_inputs": ["9", "2", "8", "1"],
                "detail_messages": ["AC not cooling, near Temple, 11:00-13:00."],
            }
        },
    )
    result = graph.invoke(state, config={"configurable": {"thread_id": "bf-invalid-recover"}})
    bf = result["backfill_result"]
    assert bf.status == BackfillOutcomeStatus.REPLACEMENT_SCHEDULED
    assert [a.outcome for a in bf.attempts] == ["scheduled"]


def test_concurrent_backfill_workers_cannot_double_contact_or_schedule(
    tmp_path: Path,
) -> None:
    """Two concurrent workers for the same vacancy cannot both contact or schedule."""
    import threading
    import time
    from app.agents.decision_agent import DecisionAgent
    from app.agents.detail_agent import DetailAgent
    from app.orchestration.backfill import WaitingListBackfillCoordinator

    db_file = tmp_path / "concurrent_backfill.db"
    engine = create_db_engine(f"sqlite:///{db_file.as_posix()}")
    init_db(engine)
    pg_factory = create_session_factory(engine)
    mongo_db = _InMemoryMongoDB()
    customers = [_orig_customer()]
    wl = _waiting_entries(2)
    techs = _techs()
    visit = _orig_visit()
    with pg_factory() as session:
        CustomerRepository(session).upsert(customers[0])
        TechnicianRepository(session).upsert(techs[0])
        VisitRepository(session).upsert(visit)
        for w in wl:
            CustomerRepository(session).upsert(
                Customer(
                    customer_id=w.customer_id,
                    name=w.name,
                    phone=w.phone,
                    location=w.location,
                )
            )
            WaitingListRepository(session).upsert(w)
        session.commit()
    persistence = PersistenceService(pg_factory, mongo_db)

    class _SlowExtractor(_ScriptedExtractor):
        def extract(self, **kwargs):  # type: ignore[override]
            time.sleep(0.15)
            return super().extract(**kwargs)

    extractor = _SlowExtractor(
        [
            RepairDetails(
                appliance_type=ApplianceType.AIR_CONDITIONER,
                appliance_problem="AC not cooling",
                address_landmark="Near Temple",
                preferred_time_slot="11:00-13:00",
                available_on_appointment_date=True,
            )
        ]
    )
    coordinator = WaitingListBackfillCoordinator(
        detail_agent=DetailAgent(extractor=extractor),
        decision_agent=DecisionAgent(),
        persistence_service=persistence,
        now_fn=_now,
    )
    customers = [_orig_customer()]
    wl = _waiting_entries(2)
    techs = _techs()
    visit = _orig_visit()
    inputs = {
        "CUST-101": {
            "answered": True,
            "ivr_inputs": ["2", "1"],
            "detail_messages": ["AC not cooling, near Temple, 11:00-13:00."],
        }
    }

    barrier = threading.Barrier(2)
    results = []
    lock = threading.Lock()

    def _worker() -> None:
        barrier.wait()
        res, _ = coordinator.run_backfill(
            original_visit=visit,
            waiting_list=wl,
            customers=customers,
            existing_visits=[visit],
            technicians=techs,
            backfill_inputs=inputs,
        )
        with lock:
            results.append(res)

    t1 = threading.Thread(target=_worker)
    t2 = threading.Thread(target=_worker)
    t1.start()
    t2.start()
    t1.join(timeout=10)
    t2.join(timeout=10)

    assert len(results) == 2
    statuses = sorted(r.status.value for r in results)
    assert statuses == [
        BackfillOutcomeStatus.BACKFILL_FAILED.value,
        BackfillOutcomeStatus.REPLACEMENT_SCHEDULED.value,
    ]
    failed = next(r for r in results if r.status == BackfillOutcomeStatus.BACKFILL_FAILED)
    assert failed.attempts == []
    with pg_factory() as session:
        assert BackfillRepository(session).has_replacement_for_visit("VIS-001") is True
        assert len(FinalScheduleRepository(session).list_by_date(TARGET_DATE)) == 1
