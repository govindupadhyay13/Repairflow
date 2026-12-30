"""PostgreSQL SQLAlchemy 2.x engine and session management."""

from __future__ import annotations

from typing import Optional

from sqlalchemy import Engine, create_engine, event
from sqlalchemy.orm import Session, sessionmaker

from app.config import settings
from app.db.postgres_models import Base


def create_db_engine(database_url: Optional[str] = None) -> Engine:
    """Create a SQLAlchemy 2.x engine from configuration or an explicit URL."""
    url = database_url or settings.postgres_url
    engine = create_engine(url, future=True, pool_pre_ping=True)

    if url.startswith("sqlite"):
        @event.listens_for(engine, "connect")
        def _enable_sqlite_foreign_keys(dbapi_conn, _connection_record) -> None:
            cursor = dbapi_conn.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

    return engine


def create_session_factory(engine: Engine) -> sessionmaker[Session]:
    """Return a configured SQLAlchemy sessionmaker."""
    return sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


def init_db(engine: Engine) -> None:
    """Create all PostgreSQL/SQLAlchemy tables (primarily for local dev/tests)."""
    Base.metadata.create_all(bind=engine)
