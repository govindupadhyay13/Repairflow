"""Pydantic schemas for Level 4 RAG Knowledge Agent."""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


class RetrievedChunk(BaseModel):
    """Single document chunk retrieved from the vector store."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    content: str = Field(..., min_length=1, description="Retrieved chunk text.")
    source: str = Field(..., min_length=1, description="Source document filename.")
    score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Normalized cosine similarity score in [0.0, 1.0].",
    )
    chunk_index: int = Field(default=0, ge=0, description="Chunk index within source.")


class KnowledgeAgentAnswer(BaseModel):
    """Structured LLM output grounded strictly in retrieved context."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    answer: str = Field(..., description="Concise answer grounded in retrieved text.")
    is_grounded: bool = Field(
        ...,
        description="True only if the retrieved context directly supports the answer.",
    )
    escalation_reason: Optional[str] = Field(
        default=None,
        description="Reason for human handoff when context is insufficient.",
    )


class KnowledgeAgentResult(BaseModel):
    """Final output returned by the Knowledge Agent."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    question: str = Field(..., description="Original customer question.")
    answer: str = Field(..., description="Concise grounded answer or escalation notice.")
    answered: bool = Field(
        ..., description="True if answered from the knowledge base."
    )
    requires_human: bool = Field(
        ..., description="True if the query must be handed off to a human."
    )
    escalation_reason: Optional[str] = Field(
        default=None,
        description="Explanation of why human escalation is required.",
    )
    sources: list[str] = Field(
        default_factory=list,
        description="Knowledge-base documents used to answer the question.",
    )
    retrieved_chunks: list[RetrievedChunk] = Field(
        default_factory=list,
        description="Retrieved chunks supporting the response.",
    )
