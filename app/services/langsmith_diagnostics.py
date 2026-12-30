"""Safe LangSmith configuration diagnostic (never exposes full API keys)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

from app.config import Settings, settings


@dataclass(frozen=True)
class LangSmithDiagnosticReport:
    """Non-sensitive LangSmith configuration diagnostic summary."""

    sdk_version: str
    tracing_enabled: bool
    credential_prefix: str
    endpoint: str
    project_name: str
    workspace_id_configured: bool
    legacy_langchain_vars_present: bool


def diagnose_langsmith_config(
    app_settings: Optional[Settings] = None,
) -> LangSmithDiagnosticReport:
    """Return a safe diagnostic report without exposing any API key."""
    import langsmith
    from langsmith import utils

    active = app_settings or settings
    raw_key = os.environ.get("LANGSMITH_API_KEY") or active.langsmith_api_key or ""
    prefix = raw_key[:8] if raw_key else "(unset)"

    legacy_present = any(
        bool(os.environ.get(name))
        for name in ("LANGCHAIN_API_KEY", "LANGCHAIN_TRACING_V2", "LANGCHAIN_PROJECT")
    )

    return LangSmithDiagnosticReport(
        sdk_version=getattr(langsmith, "__version__", "unknown"),
        tracing_enabled=bool(utils.tracing_is_enabled()),
        credential_prefix=prefix,
        endpoint=os.environ.get("LANGSMITH_ENDPOINT") or active.langsmith_endpoint,
        project_name=os.environ.get("LANGSMITH_PROJECT") or active.langsmith_project,
        workspace_id_configured=bool(
            os.environ.get("LANGSMITH_WORKSPACE_ID") or active.langsmith_workspace_id
        ),
        legacy_langchain_vars_present=legacy_present,
    )
