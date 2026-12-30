"""MongoDB client initialization and index management."""

from __future__ import annotations

from typing import Any, Optional

from app.config import settings


def create_mongo_client(uri: Optional[str] = None) -> Any:
    """Create a PyMongo MongoClient from configuration or an explicit URI."""
    import pymongo  # Lazy import so unit tests with mocks do not require pymongo

    return pymongo.MongoClient(uri or settings.mongodb_uri)


def get_mongo_database(
    client: Optional[Any] = None, db_name: Optional[str] = None
) -> Any:
    """Return the configured MongoDB database handle."""
    mongo_client = client or create_mongo_client()
    return mongo_client[db_name or settings.mongodb_db_name]


def ensure_mongo_indexes(db: Any) -> None:
    """Create indexes on frequently queried identifiers and escalation status."""
    db["call_transcripts"].create_index("call_id", unique=True)
    db["call_transcripts"].create_index("customer_id")
    db["call_transcripts"].create_index("visit_id")
    db["call_transcripts"].create_index("timestamp")

    db["extracted_details"].create_index("call_id")
    db["extracted_details"].create_index("customer_id")
    db["extracted_details"].create_index("visit_id")
    db["extracted_details"].create_index("extraction_timestamp")

    db["agent_decision_logs"].create_index("decision_id", unique=True)
    db["agent_decision_logs"].create_index("visit_id")
    db["agent_decision_logs"].create_index("customer_id")
    db["agent_decision_logs"].create_index("timestamp")

    db["human_escalations"].create_index("escalation_id", unique=True)
    db["human_escalations"].create_index("customer_id")
    db["human_escalations"].create_index("visit_id")
    db["human_escalations"].create_index("escalation_status")
    db["human_escalations"].create_index("created_at")
