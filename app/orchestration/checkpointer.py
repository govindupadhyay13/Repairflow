"""LangGraph checkpointer factory with PostgreSQL durability and MemorySaver fallback."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Optional

from langgraph.checkpoint.memory import MemorySaver

logger = logging.getLogger("repairflow.checkpointer")


@dataclass
class CheckpointerHandle:
    """Holds the active LangGraph checkpointer and its cleanup callback."""

    checkpointer: Any
    backend: str
    is_durable: bool
    _close_fn: Optional[Any] = None

    def close(self) -> None:
        """Close any underlying connection pool cleanly."""
        if self._close_fn is not None:
            self._close_fn()
            self._close_fn = None


def create_checkpointer(
    postgres_url: Optional[str] = None,
    *,
    prefer_postgres: bool = True,
    require_durable: bool = False,
) -> CheckpointerHandle:
    """Create a PostgreSQL-backed PostgresSaver when available, else MemorySaver.

    When ``require_durable=True`` (strict/production-style mode), initialization
    fails explicitly if PostgreSQL checkpointing cannot be established instead of
    silently downgrading to ``MemorySaver``.

    Note: LangGraph checkpoint tables are separate from PostgreSQL business tables
    (customers, visits, final_schedule, etc.).
    """
    if (prefer_postgres or require_durable) and postgres_url:
        pool = None
        try:
            from langgraph.checkpoint.postgres import PostgresSaver
            from psycopg_pool import ConnectionPool

            # Convert SQLAlchemy URL (postgresql+psycopg://...) to libpq URL
            libpq_url = postgres_url.replace("postgresql+psycopg://", "postgresql://")
            pool = ConnectionPool(
                conninfo=libpq_url,
                max_size=5,
                open=True,
                timeout=3.0,
                kwargs={"autocommit": True, "prepare_threshold": 0, "connect_timeout": 3},
            )
            saver = PostgresSaver(pool)
            saver.setup()
            return CheckpointerHandle(
                checkpointer=saver,
                backend="postgres",
                is_durable=True,
                _close_fn=pool.close,
            )
        except Exception as exc:
            if pool is not None:
                try:
                    pool.close()
                except Exception:
                    pass
            if require_durable:
                raise RuntimeError(
                    f"Durable PostgreSQL checkpointer initialization failed: {exc}"
                ) from exc
            logger.warning(
                "PostgreSQL checkpointer unavailable (%s); falling back to MemorySaver.",
                exc,
            )
    elif require_durable:
        raise RuntimeError(
            "Durable PostgreSQL checkpointer requires a valid POSTGRES_URL."
        )

    return CheckpointerHandle(
        checkpointer=MemorySaver(),
        backend="memory",
        is_durable=False,
    )
