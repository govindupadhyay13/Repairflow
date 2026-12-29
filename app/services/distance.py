"""Geographical distance calculation and technician ranking preparation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

from app.schemas.customer import Location
from app.schemas.technician import Technician
from app.schemas.visit import ApplianceType, TimeSlot

EARTH_RADIUS_KM = 6371.0


@dataclass(frozen=True)
class RankedTechnician:
    """Technician paired with distance in kilometres from a target location."""

    technician: Technician
    distance_km: float


def calculate_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calculate the great-circle distance in kilometres using the Haversine formula."""
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    delta_phi = math.radians(lat2 - lat1)
    delta_lambda = math.radians(lon2 - lon1)

    a = (
        math.sin(delta_phi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(delta_lambda / 2.0) ** 2
    )
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))
    return EARTH_RADIUS_KM * c


def rank_technicians_by_distance(
    technicians: list[Technician],
    target_location: Location,
    required_skill: Optional[ApplianceType] = None,
    required_slot: Optional[TimeSlot] = None,
) -> list[RankedTechnician]:
    """Filter eligible technicians by skill/slot and rank them by distance ascending.

    Note: This prepares distance-based candidate ranking for future scheduling logic
    without implementing full travel-time and repair-duration scheduling.
    """
    ranked: list[RankedTechnician] = []

    for technician in technicians:
        if required_skill is not None and required_skill not in technician.skills:
            continue
        if required_slot is not None and required_slot not in technician.available_slots:
            continue

        distance_km = calculate_distance(
            technician.base_location.latitude,
            technician.base_location.longitude,
            target_location.latitude,
            target_location.longitude,
        )
        ranked.append(
            RankedTechnician(
                technician=technician,
                distance_km=round(distance_km, 3),
            )
        )

    ranked.sort(key=lambda item: item.distance_km)
    return ranked
