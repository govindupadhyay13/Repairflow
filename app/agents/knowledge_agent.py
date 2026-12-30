"""Level 4 RAG Knowledge Agent for grounded FAQ and price-list answers."""

from __future__ import annotations

import logging
from typing import Optional, Protocol

from langchain_core.runnables import Runnable
from langchain_google_genai import ChatGoogleGenerativeAI

from app.config import settings
from app.prompts.knowledge_prompts import KNOWLEDGE_QA_PROMPT
from app.schemas.knowledge import (
    KnowledgeAgentAnswer,
    KnowledgeAgentResult,
    RetrievedChunk,
)
from app.services.persistence_service import PersistenceOutcome, PersistenceService
from app.services.rag_service import ChromaRAGService, KnowledgeRetriever

logger = logging.getLogger("repairflow.knowledge_agent")

UNAVAILABLE_MESSAGE = (
    "I could not find reliable information for this in our knowledge base. "
    "I am escalating your question to a human support specialist."
)

UNRELATED_SERVICE_MESSAGE = (
    "We do not offer or service that product/service. "
    "We only provide repair services for supported home appliances "
    "(Washing Machine, Refrigerator, Air Conditioner, Microwave, Dishwasher, Water Purifier, and Television)."
)

SUPPORTED_PRODUCT_KEYWORDS: tuple[str, ...] = (
    "washing machine",
    "washer",
    "refrigerator",
    "fridge",
    "air conditioner",
    "ac ",
    "ac?",
    "microwave",
    "dishwasher",
    "water purifier",
    "ro ",
    "television",
    "tv ",
    "tv?",
    "appliance",
    "warranty",
    "appointment",
    "visit",
    "reschedule",
    "cancel",
    "payment",
    "upi",
    "technician",
    "bengaluru",
)

UNRELATED_PRODUCT_KEYWORDS: tuple[str, ...] = (
    "laptop",
    "computer",
    "desktop",
    "mobile",
    "smartphone",
    "iphone",
    "phone",
    "tablet",
    "ipad",
    "car ",
    "car?",
    "bike",
    "scooter",
    "vehicle",
    "plumbing",
    "plumber",
    "carpenter",
    "furniture",
    "sofa",
    "painting",
    "printer",
    "camera",
    "watch",
)


def _is_unrelated_product_query(question: str) -> bool:
    """Return True when question asks about an explicitly unrelated product/service."""
    lower = f" {question.lower()} "
    if any(kw in lower for kw in SUPPORTED_PRODUCT_KEYWORDS):
        return False
    return any(kw in lower for kw in UNRELATED_PRODUCT_KEYWORDS)


class KnowledgeAnswerGenerator(Protocol):
    """Protocol for generating a grounded answer from retrieved chunks."""

    def generate(
        self, question: str, chunks: list[RetrievedChunk]
    ) -> KnowledgeAgentAnswer:
        """Generate a structured KnowledgeAgentAnswer."""
        ...


class LangChainKnowledgeGenerator:
    """Uses LangChain + Google Gemini with structured KnowledgeAgentAnswer output."""

    def __init__(
        self,
        chain: Optional[Runnable] = None,
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
        temperature: float = 0.0,
    ) -> None:
        self._chain = chain
        self._api_key = api_key if api_key is not None else settings.gemini_api_key
        self._model_name = model_name or settings.gemini_model
        self._temperature = temperature

    def _get_chain(self) -> Runnable:
        """Lazily build the LangChain prompt | structured Gemini runnable."""
        if self._chain is not None:
            return self._chain

        if not self._api_key or self._api_key == "your_gemini_api_key_here":
            raise ValueError(
                "GEMINI_API_KEY is not configured. Set it in .env or inject a mock generator."
            )

        llm = ChatGoogleGenerativeAI(
            model=self._model_name,
            google_api_key=self._api_key,
            temperature=self._temperature,
        )
        structured_llm = llm.with_structured_output(KnowledgeAgentAnswer)
        self._chain = KNOWLEDGE_QA_PROMPT | structured_llm
        return self._chain

    def generate(
        self, question: str, chunks: list[RetrievedChunk]
    ) -> KnowledgeAgentAnswer:
        """Invoke the LangChain runnable with retrieved context and validate output."""
        context = "\n\n---\n\n".join(
            f"[Source: {chunk.source} | Similarity: {chunk.score:.2f}]\n{chunk.content}"
            for chunk in chunks
        )
        raw = self._get_chain().invoke({"context": context, "question": question})
        if isinstance(raw, KnowledgeAgentAnswer):
            return raw
        return KnowledgeAgentAnswer.model_validate(raw)


class KnowledgeAgent:
    """RAG-powered Knowledge Agent with strict hallucination prevention."""

    def __init__(
        self,
        retriever: Optional[KnowledgeRetriever] = None,
        generator: Optional[KnowledgeAnswerGenerator] = None,
        similarity_threshold: Optional[float] = None,
        top_k: Optional[int] = None,
        persistence_service: Optional[PersistenceService] = None,
    ) -> None:
        self._retriever = retriever
        self._generator = generator
        self.similarity_threshold = (
            similarity_threshold
            if similarity_threshold is not None
            else settings.rag_similarity_threshold
        )
        self.top_k = top_k if top_k is not None else settings.rag_top_k
        self.persistence_service = persistence_service
        self.last_persistence_outcome: Optional[PersistenceOutcome] = None

    def _get_retriever(self) -> KnowledgeRetriever:
        if self._retriever is None:
            self._retriever = ChromaRAGService(top_k=self.top_k)
        return self._retriever

    def _get_generator(self) -> KnowledgeAnswerGenerator:
        if self._generator is None:
            self._generator = LangChainKnowledgeGenerator()
        return self._generator

    def answer_question(
        self,
        question: str,
        *,
        customer_id: Optional[str] = None,
        visit_id: Optional[str] = None,
    ) -> KnowledgeAgentResult:
        """Answer a customer question strictly from retrieved knowledge-base chunks."""
        cleaned_question = (question or "").strip()
        if not cleaned_question:
            return KnowledgeAgentResult(
                question=question or "",
                answer="Please provide a question so I can assist you, or I can connect you with a human agent.",
                answered=False,
                requires_human=True,
                escalation_reason="Empty customer question.",
                sources=[],
            )

        try:
            retrieved = self._get_retriever().retrieve(
                cleaned_question, top_k=self.top_k
            )
        except Exception as exc:
            logger.warning("Knowledge retrieval failed: %s", exc)
            return KnowledgeAgentResult(
                question=cleaned_question,
                answer=UNAVAILABLE_MESSAGE,
                answered=False,
                requires_human=True,
                escalation_reason=f"Knowledge retrieval error: {exc}",
                sources=[],
            )

        relevant_chunks = [
            chunk for chunk in retrieved if chunk.score >= self.similarity_threshold
        ]
        if not relevant_chunks:
            if _is_unrelated_product_query(cleaned_question):
                return KnowledgeAgentResult(
                    question=cleaned_question,
                    answer=UNRELATED_SERVICE_MESSAGE,
                    answered=True,
                    requires_human=False,
                    escalation_reason=None,
                    sources=[],
                )
            return KnowledgeAgentResult(
                question=cleaned_question,
                answer=UNAVAILABLE_MESSAGE,
                answered=False,
                requires_human=True,
                escalation_reason=(
                    "No knowledge-base chunks met the similarity threshold "
                    f"({self.similarity_threshold:.2f})."
                ),
                sources=[],
            )

        try:
            generated = self._get_generator().generate(
                cleaned_question, relevant_chunks
            )
            if not isinstance(generated, KnowledgeAgentAnswer):
                generated = KnowledgeAgentAnswer.model_validate(generated)
        except Exception as exc:
            logger.warning("Knowledge answer generation failed: %s", exc)
            return KnowledgeAgentResult(
                question=cleaned_question,
                answer=UNAVAILABLE_MESSAGE,
                answered=False,
                requires_human=True,
                escalation_reason=f"LLM/API failure: {exc}",
                sources=[],
            )

        if not generated.is_grounded:
            if _is_unrelated_product_query(cleaned_question):
                return KnowledgeAgentResult(
                    question=cleaned_question,
                    answer=UNRELATED_SERVICE_MESSAGE,
                    answered=True,
                    requires_human=False,
                    escalation_reason=None,
                    sources=[],
                    retrieved_chunks=relevant_chunks,
                )
            result = KnowledgeAgentResult(
                question=cleaned_question,
                answer=generated.answer or UNAVAILABLE_MESSAGE,
                answered=False,
                requires_human=True,
                escalation_reason=(
                    generated.escalation_reason
                    or "Retrieved context does not support a grounded answer."
                ),
                sources=[],
                retrieved_chunks=relevant_chunks,
            )
            if self.persistence_service is not None and customer_id is not None:
                self.last_persistence_outcome = (
                    self.persistence_service.persist_knowledge_escalation(
                        result, customer_id=customer_id, visit_id=visit_id
                    )
                )
            return result

        sources = list(dict.fromkeys(chunk.source for chunk in relevant_chunks))
        return KnowledgeAgentResult(
            question=cleaned_question,
            answer=generated.answer,
            answered=True,
            requires_human=False,
            escalation_reason=None,
            sources=sources,
            retrieved_chunks=relevant_chunks,
        )
