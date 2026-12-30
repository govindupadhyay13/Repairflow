"""Required SQL and MongoDB query definitions for RepairFlow AI."""

from __future__ import annotations

from typing import Any

# 1. Tomorrow's schedule grouped and ordered by technician
GET_TOMORROW_SCHEDULE_SQL = """
SELECT
    t.name AS technician_name,
    c.name AS customer_name,
    fs.appointment_date,
    fs.start_time,
    fs.end_time,
    COALESCE(v.appliance_type, 'unknown') AS appliance_type,
    fs.allocation_status
FROM final_schedule AS fs
INNER JOIN technicians AS t ON t.technician_id = fs.technician_id
INNER JOIN customers AS c ON c.customer_id = fs.customer_id
LEFT JOIN visits AS v ON v.visit_id = fs.visit_id
WHERE fs.appointment_date = :target_date
GROUP BY
    t.technician_id,
    t.name,
    c.name,
    fs.appointment_date,
    fs.start_time,
    fs.end_time,
    v.appliance_type,
    fs.allocation_status
ORDER BY
    t.name ASC,
    fs.start_time ASC;
""".strip()

# 2. Cancelled visits
GET_CANCELLED_VISITS_SQL = """
SELECT
    v.visit_id,
    c.customer_id,
    c.name AS customer_name,
    v.appointment_date,
    v.preferred_slot,
    v.appliance_type,
    v.booking_status
FROM visits AS v
INNER JOIN customers AS c ON c.customer_id = v.customer_id
WHERE v.booking_status = 'cancelled'
ORDER BY v.appointment_date ASC, v.visit_id ASC;
""".strip()

# 3. Technicians with no appointments on a given date
GET_IDLE_TECHNICIANS_SQL = """
SELECT
    t.technician_id,
    t.name AS technician_name
FROM technicians AS t
LEFT JOIN final_schedule AS fs
    ON fs.technician_id = t.technician_id
    AND fs.appointment_date = :target_date
WHERE fs.schedule_id IS NULL
ORDER BY t.technician_id ASC;
""".strip()


def build_human_escalations_filter(
    escalation_status: str | None = None,
) -> dict[str, Any]:
    """Build a MongoDB filter for querying human_escalations."""
    if escalation_status is None:
        return {}
    return {"escalation_status": escalation_status}


def build_customer_transcript_filter(customer_id: str) -> dict[str, Any]:
    """Build a MongoDB filter for retrieving a customer's call transcripts."""
    return {"customer_id": customer_id}


def build_visit_decision_logs_filter(visit_id: str) -> dict[str, Any]:
    """Build a MongoDB filter for finding decision logs for a visit."""
    return {"visit_id": visit_id}
