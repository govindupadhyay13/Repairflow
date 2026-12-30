"""Centralized configuration for RepairFlow AI loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
KNOWLEDGE_BASE_DIR = BASE_DIR / "knowledge_base"
CHROMA_PERSIST_DIR = DATA_DIR / "chroma_db"

load_dotenv(BASE_DIR / ".env")


def _parse_service_date(raw_date: str | None, timezone_name: str) -> date:
    """Return the configured service date or today's date in the configured timezone."""
    if raw_date and raw_date.strip():
        try:
            return date.fromisoformat(raw_date.strip())
        except ValueError as exc:
            raise ValueError(
                f"Invalid SERVICE_DATE '{raw_date}'. Expected ISO format YYYY-MM-DD."
            ) from exc

    try:
        tz = ZoneInfo(timezone_name)
        return datetime.now(tz).date()
    except ZoneInfoNotFoundError as exc:
        raise ValueError(f"Invalid TIMEZONE '{timezone_name}'.") from exc


@dataclass(frozen=True)
class Settings:
    """Application settings loaded from environment variables."""

    app_name: str
    repair_service_company_name: str
    environment: str
    timezone: str
    service_date: date
    gemini_api_key: str
    gemini_model: str
    gemini_embedding_model: str
    rag_similarity_threshold: float
    rag_top_k: int
    default_appointment_duration_minutes: int
    travel_buffer_minutes: int
    postgres_url: str
    mongodb_uri: str
    mongodb_db_name: str
    langsmith_tracing: bool
    langsmith_api_key: str
    langsmith_project: str
    langsmith_endpoint: str
    langsmith_workspace_id: str
    data_dir: Path = DATA_DIR
    knowledge_base_dir: Path = KNOWLEDGE_BASE_DIR
    chroma_persist_dir: Path = CHROMA_PERSIST_DIR

    @property
    def tomorrow_date(self) -> date:
        """Return tomorrow's appointment date relative to the configured service date."""
        return self.service_date + timedelta(days=1)


def get_settings() -> Settings:
    """Load and return application settings from the current environment."""
    timezone = os.getenv("TIMEZONE", "Asia/Kolkata").strip() or "Asia/Kolkata"
    service_date = _parse_service_date(os.getenv("SERVICE_DATE"), timezone)

    return Settings(
        app_name=os.getenv("APP_NAME", "RepairFlow AI").strip() or "RepairFlow AI",
        repair_service_company_name=os.getenv(
            "REPAIR_SERVICE_COMPANY_NAME", "Home Appliance Repair Services"
        ).strip()
        or "Home Appliance Repair Services",
        environment=os.getenv("APP_ENV", "development").strip() or "development",
        timezone=timezone,
        service_date=service_date,
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()
        or "gemini-2.5-flash",
        gemini_embedding_model=os.getenv(
            "GEMINI_EMBEDDING_MODEL", "models/text-embedding-004"
        ).strip()
        or "models/text-embedding-004",
        rag_similarity_threshold=float(
            os.getenv("RAG_SIMILARITY_THRESHOLD", "0.65").strip() or "0.65"
        ),
        rag_top_k=int(os.getenv("RAG_TOP_K", "4").strip() or "4"),
        default_appointment_duration_minutes=int(
            os.getenv("APPOINTMENT_DURATION_MINUTES", "90").strip() or "90"
        ),
        travel_buffer_minutes=int(
            os.getenv("TRAVEL_BUFFER_MINUTES", "30").strip() or "30"
        ),
        postgres_url=os.getenv(
            "POSTGRES_URL",
            "postgresql+psycopg://postgres:postgres@localhost:5432/repairflow",
        ).strip(),
        mongodb_uri=os.getenv("MONGODB_URI", "mongodb://localhost:27017").strip(),
        mongodb_db_name=os.getenv("MONGODB_DB_NAME", "repairflow").strip()
        or "repairflow",
        langsmith_tracing=os.getenv("LANGSMITH_TRACING", "false")
        .strip()
        .lower()
        in ("1", "true", "yes"),
        langsmith_api_key=os.getenv("LANGSMITH_API_KEY", "").strip(),
        langsmith_project=os.getenv("LANGSMITH_PROJECT", "repairflow-ai").strip()
        or "repairflow-ai",
        langsmith_endpoint=os.getenv(
            "LANGSMITH_ENDPOINT", "https://api.smith.langchain.com"
        ).strip()
        or "https://api.smith.langchain.com",
        langsmith_workspace_id=os.getenv("LANGSMITH_WORKSPACE_ID", "").strip(),
    )


settings = get_settings()
