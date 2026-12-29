"""Unit and data-integrity tests for RepairFlow AI Level 1 foundation."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.config import settings
from app.schemas import (
    ApplianceType,
    BookingStatus,
    CallStatus,
    ConfirmationStatus,
    ContactPreferences,
    Customer,
    CustomerChoice,
    FinalDecision,
    Language,
    Location,
    PriorityLevel,
    RepairState,
    Technician,
    TimeSlot,
    Visit,
    WaitingListEntry,
)
from app.services import calculate_distance, rank_technicians_by_distance
from app.utils import (
    DataFileNotFoundError,
    DataValidationError,
    load_all_datasets,
    load_customers,
    load_technicians,
    load_visits,
    load_waiting_list,
)


def test_all_mock_datasets_load_and_validate() -> None:
    """All four mock JSON datasets load and pass Pydantic validation."""
    datasets = load_all_datasets()

    assert all(isinstance(c, Customer) for c in datasets.customers)
    assert all(isinstance(v, Visit) for v in datasets.visits)
    assert all(isinstance(t, Technician) for t in datasets.technicians)
    assert all(isinstance(w, WaitingListEntry) for w in datasets.waiting_list)


def test_expected_record_counts() -> None:
    """Verify exact mock dataset counts: 10 customers, 10 visits, 3 techs, 4 waiting."""
    datasets = load_all_datasets()

    assert len(datasets.customers) == 10
    assert len(datasets.visits) == 10
    assert len(datasets.technicians) == 3
    assert len(datasets.waiting_list) == 4


def test_customer_references_are_valid_and_waiting_list_is_separate() -> None:
    """Every visit references an existing customer, and waiting-list IDs are distinct."""
    datasets = load_all_datasets()
    customer_ids = {c.customer_id for c in datasets.customers}
    booked_customer_ids = {v.customer_id for v in datasets.visits}
    waiting_customer_ids = {w.customer_id for w in datasets.waiting_list}

    assert booked_customer_ids.issubset(customer_ids)
    assert waiting_customer_ids.isdisjoint(customer_ids)
    assert waiting_customer_ids.isdisjoint(booked_customer_ids)


def test_visits_have_no_initial_technician_assignments() -> None:
    """All 10 mock visits start unassigned (technician_id=None) and technicians are valid."""
    datasets = load_all_datasets()

    for visit in datasets.visits:
        assert visit.technician_id is None

    for tech in datasets.technicians:
        assert isinstance(tech.base_location, Location)
        assert len(tech.available_slots) >= 2
        assert len(tech.skills) >= 1


def test_waiting_list_schema_and_fifo_queue() -> None:
    """WaitingListEntry uses FIFO queue_position and excludes appliance/slot/priority."""
    for removed_field in ("appliance_type", "preferred_slot", "priority"):
        assert removed_field not in WaitingListEntry.model_fields
    for required_field in (
        "customer_id",
        "name",
        "phone",
        "location",
        "queue_position",
        "waiting_status",
    ):
        assert required_field in WaitingListEntry.model_fields

    waiting_list = load_waiting_list()
    assert [entry.queue_position for entry in waiting_list] == [1, 2, 3, 4]
    assert all(isinstance(entry.location, Location) for entry in waiting_list)


def test_appointment_dates_are_dynamically_tomorrow() -> None:
    """All visits resolve to tomorrow relative to the configured service date."""
    visits = load_visits()
    expected_tomorrow = settings.tomorrow_date
    assert all(v.appointment_date == expected_tomorrow for v in visits)

    custom_service_date = date(2027, 3, 15)
    shifted_visits = load_visits(service_date=custom_service_date)
    assert all(
        v.appointment_date == custom_service_date + timedelta(days=1)
        for v in shifted_visits
    )


def test_no_duplicate_visit_ids() -> None:
    """Visit IDs across the appointments dataset must be unique."""
    visits = load_visits()
    visit_ids = [v.visit_id for v in visits]
    assert len(visit_ids) == len(set(visit_ids))


def test_invalid_booking_status_is_rejected() -> None:
    """Invalid booking_status values must raise a Pydantic ValidationError."""
    with pytest.raises(ValidationError):
        Visit(
            visit_id="VIS-999",
            customer_id="CUST-001",
            appointment_date=settings.tomorrow_date,
            preferred_slot=TimeSlot.MORNING_EARLY,
            technician_id="TECH-001",
            appliance_type=ApplianceType.REFRIGERATOR,
            booking_status="in_progress_invalid",  # type: ignore[arg-type]
            confirmation_status=ConfirmationStatus.PENDING,
        )


def test_invalid_indian_phone_is_rejected() -> None:
    """Non-Indian or malformed phone numbers must raise a ValidationError."""
    with pytest.raises(ValidationError):
        Customer(
            customer_id="CUST-999",
            name="Test User",
            phone="9811234501",  # missing +91 prefix
            location=Location(
                address="Indiranagar, Bengaluru",
                latitude=12.9784,
                longitude=77.6408,
            ),
        )


def test_customer_has_no_language_preference_and_validates_location() -> None:
    """Customer model excludes language/do_not_call and requires structured Location."""
    assert "language_preference" not in Customer.model_fields
    assert "language" not in Customer.model_fields
    assert "do_not_call" not in Customer.model_fields
    assert "location" in Customer.model_fields

    with pytest.raises(ValidationError):
        Customer(
            customer_id="CUST-998",
            name="Test User",
            phone="+919811234599",
            location=Location(
                address="   ",
                latitude=12.9784,
                longitude=77.6408,
            ),
        )


def test_location_coordinate_bounds_validation() -> None:
    """Latitude must be in [-90, 90] and longitude must be in [-180, 180]."""
    valid = Location(address="Bengaluru", latitude=12.9716, longitude=77.5946)
    assert valid.latitude == 12.9716
    assert valid.longitude == 77.5946

    for bad_lat in (-90.1, 90.1):
        with pytest.raises(ValidationError):
            Location(address="Invalid Lat", latitude=bad_lat, longitude=77.5946)

    for bad_lon in (-180.1, 180.1):
        with pytest.raises(ValidationError):
            Location(address="Invalid Lon", latitude=12.9716, longitude=bad_lon)


def test_calculate_distance_identical_and_known_coordinates() -> None:
    """Haversine distance is 0 for identical points and matches known city distance."""
    assert calculate_distance(12.9716, 77.5946, 12.9716, 77.5946) == pytest.approx(
        0.0, abs=1e-9
    )

    # Bengaluru (12.9716, 77.5946) to Chennai (13.0827, 80.2707) is ~290.2 km
    blore_to_chennai = calculate_distance(12.9716, 77.5946, 13.0827, 80.2707)
    assert blore_to_chennai == pytest.approx(290.2, abs=2.0)


def test_rank_technicians_by_distance() -> None:
    """Eligible technicians are filtered by skill/slot and ranked nearest-first."""
    technicians = load_technicians()
    indiranagar_target = Location(
        address="100 Feet Road, Indiranagar, Bengaluru",
        latitude=12.9784,
        longitude=77.6408,
    )

    ranked_ac = rank_technicians_by_distance(
        technicians,
        target_location=indiranagar_target,
        required_skill=ApplianceType.AIR_CONDITIONER,
        required_slot=TimeSlot.EVENING_LATE,
    )

    assert len(ranked_ac) == 2
    assert ranked_ac[0].technician.technician_id == "TECH-001"
    assert ranked_ac[1].technician.technician_id == "TECH-003"
    assert ranked_ac[0].distance_km < ranked_ac[1].distance_km


def test_contact_preferences_defaults_and_validation() -> None:
    """ContactPreferences excludes preferred_channel, defaults opt-out False, validates window."""
    assert "preferred_channel" not in ContactPreferences.model_fields
    prefs = ContactPreferences()
    assert prefs.preferred_call_window is None
    assert prefs.voice_call_opt_out is False

    custom_prefs = ContactPreferences(
        preferred_call_window="22:00-02:00",
    )
    assert custom_prefs.preferred_call_window == "22:00-02:00"
    assert custom_prefs.voice_call_opt_out is False

    for bad_window in ("invalid", "9:00-11:00", "25:00-02:00"):
        with pytest.raises(ValidationError):
            ContactPreferences(preferred_call_window=bad_window)


def test_company_name_is_configurable_and_not_shramii() -> None:
    """Repair service company name is configurable and does not hardcode Shramii."""
    assert settings.repair_service_company_name
    assert "shramii" not in settings.repair_service_company_name.lower()


def test_missing_dataset_file_raises_meaningful_error(tmp_path: Path) -> None:
    """Loading a non-existent JSON file raises DataFileNotFoundError."""
    missing = tmp_path / "does_not_exist.json"
    with pytest.raises(DataFileNotFoundError):
        load_customers(missing)


def test_invalid_json_record_raises_validation_error(tmp_path: Path) -> None:
    """Malformed or schema-invalid JSON records raise DataValidationError."""
    bad_file = tmp_path / "bad_technicians.json"
    bad_file.write_text('[{"technician_id": "TECH-X"}]', encoding="utf-8")

    with pytest.raises(DataValidationError):
        load_technicians(bad_file)


def test_repair_state_initialization() -> None:
    """Preliminary RepairState schema initializes with expected defaults and fields."""
    state = RepairState(
        customer_id="CUST-001",
        visit_id="VIS-001",
        call_status=CallStatus.IN_PROGRESS,
        customer_choice=CustomerChoice.CONFIRM,
        customer_language=Language.HINDI,
        extracted_appliance_problem="AC not cooling properly",
        address_landmark="Near Metro Pillar 42, Indiranagar",
        preferred_time_slot=TimeSlot.MORNING_EARLY,
        urgency_level=PriorityLevel.HIGH,
        final_decision=FinalDecision.CONFIRMED,
        decision_reason="Customer confirmed tomorrow morning slot.",
        human_escalation_required=False,
    )

    assert state.customer_id == "CUST-001"
    assert state.final_decision == FinalDecision.CONFIRMED
    assert state.human_escalation_required is False
