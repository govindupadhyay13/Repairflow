"""End-to-end application entrypoint for RepairFlow AI (Level 8)."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Callable, Optional
from datetime import datetime

from sqlalchemy import Engine, text
from sqlalchemy.orm import Session, sessionmaker

from app.config import Settings, settings
from app.db.mongo import create_mongo_client, ensure_mongo_indexes, get_mongo_database
from app.db.postgres import create_db_engine, create_session_factory, init_db
from app.orchestration.checkpointer import CheckpointerHandle, create_checkpointer
from app.orchestration.workflow import build_repairflow_graph, configure_langsmith_env
from app.services.call_logger import CallLogger
from app.services.llm_client import DetailExtractor
from app.services.persistence_service import PersistenceService
from app.services.rag_service import KnowledgeRetriever

logger = logging.getLogger("repairflow.app")


@dataclass(frozen=True)
class DatabaseHealth:
    """Startup connectivity status for PostgreSQL and MongoDB."""

    postgres_available: bool
    mongo_available: bool
    checkpointer_backend: str
    errors: list[str]


class RepairFlowApplication:
    """Coordinated application lifecycle connecting DBs, agents, and LangGraph."""

    def __init__(
        self,
        *,
        app_settings: Optional[Settings] = None,
        pg_engine: Optional[Engine] = None,
        mongo_client: Optional[Any] = None,
        mongo_db: Optional[Any] = None,
        checkpointer_handle: Optional[CheckpointerHandle] = None,
        detail_extractor: Optional[DetailExtractor] = None,
        knowledge_retriever: Optional[KnowledgeRetriever] = None,
        knowledge_generator: Optional[Any] = None,
        call_logger: Optional[CallLogger] = None,
        now_fn: Optional[Callable[[], datetime]] = None,
        prefer_postgres_checkpointer: bool = True,
        startup_mode: str = "development",
        init_tables: bool = False,
    ) -> None:
        normalized_mode = startup_mode.strip().lower()
        if normalized_mode not in {"development", "strict"}:
            raise ValueError(
                f"Invalid startup_mode '{startup_mode}'. Expected 'development' or 'strict'."
            )

        self.settings = app_settings or settings
        self.startup_mode = normalized_mode
        self._owns_pg_engine = pg_engine is None
        self._owns_mongo_client = mongo_client is None and mongo_db is None
        self._owns_checkpointer = checkpointer_handle is None
        self.checkpointer_handle: Optional[CheckpointerHandle] = checkpointer_handle

        self.pg_engine = pg_engine or create_db_engine(self.settings.postgres_url)
        self.pg_session_factory: sessionmaker[Session] = create_session_factory(
            self.pg_engine
        )

        self.mongo_client = mongo_client
        self.mongo_db = mongo_db
        if self.mongo_db is None:
            try:
                self.mongo_client = create_mongo_client(self.settings.mongodb_uri)
                self.mongo_db = get_mongo_database(
                    self.mongo_client, self.settings.mongodb_db_name
                )
            except Exception as exc:
                if self.startup_mode == "strict":
                    self.close()
                    raise RuntimeError(
                        f"MongoDB client initialization failed in strict mode: {exc}"
                    ) from exc
                logger.warning("MongoDB client initialization failed: %s", exc)

        self.persistence_service: Optional[PersistenceService] = (
            PersistenceService(self.pg_session_factory, self.mongo_db)
            if self.mongo_db is not None
            else None
        )

        try:
            self.checkpointer_handle = checkpointer_handle or create_checkpointer(
                self.settings.postgres_url,
                prefer_postgres=True if self.startup_mode == "strict" else prefer_postgres_checkpointer,
                require_durable=(self.startup_mode == "strict"),
            )
        except Exception:
            self.close()
            raise

        if self.startup_mode == "strict":
            if not self.checkpointer_handle.is_durable:
                self.close()
                raise RuntimeError(
                    "Strict startup mode requires a durable PostgreSQL checkpointer."
                )
            health = self.verify_health(init_tables=init_tables)
            if not health.postgres_available or not health.mongo_available:
                self.close()
                raise RuntimeError(
                    "Strict startup health check failed: " + "; ".join(health.errors)
                )

        configure_langsmith_env(self.settings)

        self.graph = build_repairflow_graph(
            detail_extractor=detail_extractor,
            knowledge_retriever=knowledge_retriever,
            knowledge_generator=knowledge_generator,
            persistence_service=self.persistence_service,
            mongo_db=self.mongo_db,
            call_logger=call_logger,
            checkpointer=self.checkpointer_handle.checkpointer,
            now_fn=now_fn,
        )

    def verify_health(self, init_tables: bool = False) -> DatabaseHealth:
        """Verify PostgreSQL and MongoDB availability without logging secrets."""
        errors: list[str] = []
        pg_ok = False
        mongo_ok = False

        try:
            with self.pg_engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            if init_tables:
                init_db(self.pg_engine)
            pg_ok = True
        except Exception as exc:
            errors.append(f"PostgreSQL unavailable: {exc}")

        if self.mongo_db is not None:
            try:
                if self.mongo_client is not None:
                    self.mongo_client.admin.command("ping")
                    ensure_mongo_indexes(self.mongo_db)
                mongo_ok = True
            except Exception as exc:
                errors.append(f"MongoDB unavailable: {exc}")
        else:
            errors.append("MongoDB database handle is not configured.")

        return DatabaseHealth(
            postgres_available=pg_ok,
            mongo_available=mongo_ok,
            checkpointer_backend=self.checkpointer_handle.backend,
            errors=errors,
        )

    def close(self) -> None:
        """Cleanly close database engines, MongoDB clients, and checkpointer pools."""
        if self._owns_checkpointer and self.checkpointer_handle is not None:
            self.checkpointer_handle.close()
        if self._owns_mongo_client and self.mongo_client is not None:
            try:
                self.mongo_client.close()
            except Exception:
                pass
        if self._owns_pg_engine:
            self.pg_engine.dispose()

    def __enter__(self) -> "RepairFlowApplication":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
