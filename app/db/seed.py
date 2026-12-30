"""Idempotent PostgreSQL seed script importing existing mock JSON datasets."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Optional

from sqlalchemy.orm import Session

from app.db.postgres import create_db_engine, create_session_factory, init_db
from app.repositories.postgres_repos import (
    CustomerRepository,
    TechnicianRepository,
    VisitRepository,
    WaitingListRepository,
)
from app.schemas.customer import ContactPreferences, Customer
from app.utils.data_loader import load_all_datasets


@dataclass(frozen=True)
class SeedSummary:
    """Counts of records seeded into PostgreSQL."""

    customers_seeded: int
    technicians_seeded: int
    visits_seeded: int
    waiting_list_seeded: int


def seed_database(
    session: Session,
    data_dir: Optional[Path] = None,
    service_date: Optional[date] = None,
) -> SeedSummary:
    """Idempotently seed customers, technicians, visits, and waiting list."""
    datasets = load_all_datasets(data_dir=data_dir, service_date=service_date)

    customer_repo = CustomerRepository(session)
    tech_repo = TechnicianRepository(session)
    visit_repo = VisitRepository(session)
    waiting_repo = WaitingListRepository(session)

    # Seed booked customers
    for customer in datasets.customers:
        customer_repo.upsert(customer)

    # Ensure waiting-list customers also exist in `customers` for FK integrity
    # using only their existing waiting_list.json attributes (no invented data).
    for wl_entry in datasets.waiting_list:
        if customer_repo.get(wl_entry.customer_id) is None:
            customer_repo.upsert(
                Customer(
                    customer_id=wl_entry.customer_id,
                    name=wl_entry.name,
                    phone=wl_entry.phone,
                    location=wl_entry.location,
                    contact_preferences=ContactPreferences(),
                )
            )

    for tech in datasets.technicians:
        tech_repo.upsert(tech)

    for visit in datasets.visits:
        visit_repo.upsert(visit)

    for wl_entry in datasets.waiting_list:
        waiting_repo.upsert(wl_entry)

    session.commit()
    return SeedSummary(
        customers_seeded=len(datasets.customers) + len(datasets.waiting_list),
        technicians_seeded=len(datasets.technicians),
        visits_seeded=len(datasets.visits),
        waiting_list_seeded=len(datasets.waiting_list),
    )


def main() -> None:
    """CLI entrypoint to initialize tables (if needed) and run idempotent seeding."""
    engine = create_db_engine()
    init_db(engine)
    session_factory = create_session_factory(engine)
    with session_factory() as session:
        summary = seed_database(session)
    print(
        f"Seeded {summary.customers_seeded} customers, "
        f"{summary.technicians_seeded} technicians, "
        f"{summary.visits_seeded} visits, "
        f"{summary.waiting_list_seeded} waiting-list entries."
    )


if __name__ == "__main__":
    main()
