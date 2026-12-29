"""Prompt templates for RepairFlow AI LLM-powered agents."""

from app.prompts.detail_prompts import (
    DETAIL_EXTRACTION_PROMPT,
    DETAIL_EXTRACTION_SYSTEM_PROMPT,
)
from app.prompts.knowledge_prompts import (
    KNOWLEDGE_QA_PROMPT,
    KNOWLEDGE_SYSTEM_PROMPT,
)

__all__ = [
    "DETAIL_EXTRACTION_PROMPT",
    "DETAIL_EXTRACTION_SYSTEM_PROMPT",
    "KNOWLEDGE_QA_PROMPT",
    "KNOWLEDGE_SYSTEM_PROMPT",
]
