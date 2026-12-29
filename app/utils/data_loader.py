"""Reusable JSON dataset loaders with Pydantic validation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Optional, TypeVar

from pydantic import BaseModel, ValidationError

from app.config import DATA_DIR, settings
from app.schemas.customer import Customer, WaitingListEntry
from app.schemas.technician import Technician
from app.schemas.visit import Visit

T = TypeVar("T", bound=BaseModel)

TOMORROW_TOKEN = "TOMORROW"


class DataFileNotFoundError(FileNotFoundError):
    """Raised when an expected dataset JSON file does not exist."""


class DataValidationError(ValueError):
    """Raised when JSON data is malformed or fails Pydantic validation."""


@dataclass(frozen=True)
class LoadedDatasets:
    """Container for all validated RepairFlow AI mock datasets."""

    customers: list[Customer]
    visits: list[Visit]
    technicians: list[Technician]
    waiting_list: list[WaitingListEntry]


def _load_json_records(file_path: Path) -> list[dict[str, Any]]:
    """Read a JSON file and ensure its top-level structure is a list of objects."""
    if not file_path.exists():
        raise DataFileNotFoundError(f"Dataset file not found: {file_path}")

    try:
        raw_text = file_path.read_text(encoding="utf-8")
        payload = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise DataValidationError(
            f"Invalid JSON syntax in {file_path}: {exc}"
        ) from exc

    if not isinstance(payload, list):
        raise DataValidationError(
            f"Expected a JSON array of records in {file_path}, got {type(payload).__name__}."
        )

    return payload


def _validate_records(
    records: list[dict[str, Any]], model_cls: type[T], source: Path
) -> list[T]:
    """Validate a list of raw dicts into typed Pydantic model instances."""
    validated: list[T] = []
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise DataValidationError(
                f"Record at index {index} in {source} must be a JSON object."
            )
        try:
            validated.append(model_cls.model_validate(record))
        except ValidationError as exc:
            raise DataValidationError(
                f"Validation failed for {model_cls.__name__} at index {index} in {source}: {exc}"
            ) from exc
    return validated


def _resolve_appointment_date(raw_value: Any, target_tomorrow: date) -> Any:
    """Resolve dynamic date tokens (e.g. 'TOMORROW') into an ISO date string."""
    if isinstance(raw_value, str) and raw_value.strip().upper() == TOMORROW_TOKEN:
        return target_tomorrow.isoformat()
    return raw_value


def load_customers(file_path: Optional[Path] = None) -> list[Customer]:
    """Load and validate customer records from JSON."""
    path = file_path or (DATA_DIR / "customers.json")
    records = _load_json_records(path)
    return _validate_records(records, Customer, path)


def load_technicians(file_path: Optional[Path] = None) -> list[Technician]:
    """Load and validate technician records from JSON."""
    path = file_path or (DATA_DIR / "technicians.json")
    records = _load_json_records(path)
    return _validate_records(records, Technician, path)


def load_visits(
    file_path: Optional[Path] = None,
    service_date: Optional[date] = None,
) -> list[Visit]:
    """Load and validate visit records from JSON, resolving dynamic tomorrow dates."""
    path = file_path or (DATA_DIR / "visits.json")
    base_date = service_date or settings.service_date
    tomorrow = base_date + timedelta(days=1)

    records = _load_json_records(path)
    resolved_records: list[dict[str, Any]] = []
    for record in records:
        if isinstance(record, dict) and "appointment_date" in record:
            updated = dict(record)
            updated["appointment_date"] = _resolve_appointment_date(
                record["appointment_date"], tomorrow
            )
            resolved_records.append(updated)
        else:
            resolved_records.append(record)

    return _validate_records(resolved_records, Visit, path)


def load_waiting_list(file_path: Optional[Path] = None) -> list[WaitingListEntry]:
    """Load and validate waiting-list records from JSON."""
    path = file_path or (DATA_DIR / "waiting_list.json")
    records = _load_json_records(path)
    return _validate_records(records, WaitingListEntry, path)


def load_all_datasets(
    data_dir: Optional[Path] = None,
    service_date: Optional[date] = None,
) -> LoadedDatasets:
    """Load and validate all four RepairFlow AI mock datasets."""
    base_dir = data_dir or DATA_DIR
    return LoadedDatasets(
        customers=load_customers(base_dir / "customers.json"),
        visits=load_visits(base_dir / "visits.json", service_date=service_date),
        technicians=load_technicians(base_dir / "technicians.json"),
        waiting_list=load_waiting_list(base_dir / "waiting_list.json"),
    )
