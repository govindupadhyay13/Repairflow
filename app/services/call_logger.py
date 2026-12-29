"""Structured call logging and JSON session persistence."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

from app.config import BASE_DIR
from app.schemas.call import CallLogEntry, CallSession

DEFAULT_CALL_LOG_DIR = BASE_DIR / "logs" / "calls"

logger = logging.getLogger("repairflow.calling_agent")


class CallLogger:
    """Logs call events in structured format and persists CallSession to JSON."""

    def __init__(self, log_dir: Optional[Path] = None) -> None:
        self.log_dir = log_dir or DEFAULT_CALL_LOG_DIR

    def log_event(self, entry: CallLogEntry) -> None:
        """Emit a structured log record for a single call interaction event."""
        payload = entry.model_dump(mode="json")
        logger.info(json.dumps(payload, ensure_ascii=False))

    def save_session(self, session: CallSession) -> Path:
        """Persist the complete CallSession (with conversation history) to JSON."""
        self.log_dir.mkdir(parents=True, exist_ok=True)
        output_path = self.log_dir / f"{session.call_id}.json"
        output_path.write_text(
            session.model_dump_json(indent=2),
            encoding="utf-8",
        )
        return output_path
