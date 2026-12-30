"""Live MongoDB integration tests (skipped unless REPAIRFLOW_TEST_MONGODB_URI is set)."""

from __future__ import annotations

import os

import pytest

TEST_MONGO_URI = os.getenv("REPAIRFLOW_TEST_MONGODB_URI", "").strip()

pytestmark = [
    pytest.mark.live_mongodb,
    pytest.mark.skipif(
        not TEST_MONGO_URI,
        reason="REPAIRFLOW_TEST_MONGODB_URI not set; skipping live MongoDB tests.",
    ),
]


def test_live_mongodb_indexes_and_repositories() -> None:
    """Verify real MongoDB connection, index creation, and repository roundtrips."""
    from app.db import create_mongo_client, ensure_mongo_indexes, get_mongo_database
    from app.repositories import CallTranscriptRepository, HumanEscalationRepository
    from app.schemas import CallSession, CallStatus

    client = create_mongo_client(TEST_MONGO_URI)
    test_db_name = "repairflow_ai_test"
    assert "test" in test_db_name
    try:
        db = get_mongo_database(client, db_name=test_db_name)
        ensure_mongo_indexes(db)

        transcript_repo = CallTranscriptRepository(db)
        esc_repo = HumanEscalationRepository(db)

        transcript_repo.save_transcript(
            CallSession(
                call_id="LIVE-CALL-1",
                customer_id="CUST-001",
                visit_id="VIS-001",
                call_status=CallStatus.COMPLETED,
            )
        )
        assert len(transcript_repo.find_by_customer("CUST-001")) >= 1

        esc_repo.save_escalation(
            customer_id="CUST-001",
            visit_id="VIS-001",
            source_agent="knowledge_agent",
            escalation_reason="Live test escalation",
            context={},
            escalation_status="open",
        )
        assert len(esc_repo.find_all(escalation_status="open")) >= 1
    finally:
        client.drop_database("repairflow_ai_test")
        client.close()
