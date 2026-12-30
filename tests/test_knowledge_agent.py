"""Automated tests for Level 4 RAG KnowledgeAgent with mocked retrieval & LLM."""

from __future__ import annotations

from typing import Optional

from langchain_core.runnables import RunnableLambda

from app.agents import KnowledgeAgent
from app.agents.knowledge_agent import LangChainKnowledgeGenerator
from app.schemas import KnowledgeAgentAnswer, RetrievedChunk
from app.services import load_knowledge_documents, split_knowledge_documents


class _MockRetriever:
    """Deterministic mock retriever returning preconfigured chunks."""

    def __init__(self, chunks: list[RetrievedChunk]) -> None:
        self._chunks = chunks
        self.queries: list[str] = []

    def retrieve(
        self, query: str, top_k: Optional[int] = None
    ) -> list[RetrievedChunk]:
        self.queries.append(query)
        return self._chunks[:top_k] if top_k else self._chunks


class _MockGenerator:
    """Deterministic mock generator returning a preset answer or raising."""

    def __init__(self, response: KnowledgeAgentAnswer | Exception) -> None:
        self._response = response
        self.called = False

    def generate(
        self, question: str, chunks: list[RetrievedChunk]
    ) -> KnowledgeAgentAnswer:
        self.called = True
        if isinstance(self._response, Exception):
            raise self._response
        return self._response


def test_knowledge_base_documents_load_and_split() -> None:
    """FAQ and price_list markdown files load and split with source metadata."""
    docs = load_knowledge_documents()
    sources = {d.metadata["source"] for d in docs}
    assert sources == {"faq.md", "price_list.md"}

    chunks = split_knowledge_documents(docs, chunk_size=400, chunk_overlap=50)
    assert len(chunks) >= 4
    assert all("source" in c.metadata and "chunk_index" in c.metadata for c in chunks)


def test_question_answered_from_faq() -> None:
    """1. Question answered using retrieved FAQ chunk."""
    retriever = _MockRetriever(
        [
            RetrievedChunk(
                content="We accept UPI, cash, and debit/credit cards upon completion.",
                source="faq.md",
                score=0.89,
                chunk_index=3,
            )
        ]
    )
    generator = _MockGenerator(
        KnowledgeAgentAnswer(
            answer="We accept UPI, cash, and debit/credit cards upon completion.",
            is_grounded=True,
        )
    )
    agent = KnowledgeAgent(retriever=retriever, generator=generator, similarity_threshold=0.65)

    result = agent.answer_question("What payment methods do you accept?")

    assert result.answered is True
    assert result.requires_human is False
    assert result.escalation_reason is None
    assert result.sources == ["faq.md"]
    assert "UPI" in result.answer


def test_question_answered_from_price_list() -> None:
    """2. Question answered using retrieved price_list.md chunk."""
    retriever = _MockRetriever(
        [
            RetrievedChunk(
                content="Washing Machine Inspection & Diagnosis: ₹299. Drain Pump Replacement: ₹1,200.",
                source="price_list.md",
                score=0.92,
                chunk_index=0,
            )
        ]
    )
    generator = _MockGenerator(
        KnowledgeAgentAnswer(
            answer="Washing machine inspection is ₹299 (mock price) and drain pump replacement is ₹1,200.",
            is_grounded=True,
        )
    )
    agent = KnowledgeAgent(retriever=retriever, generator=generator, similarity_threshold=0.65)

    result = agent.answer_question("How much is washing machine inspection?")

    assert result.answered is True
    assert result.requires_human is False
    assert result.sources == ["price_list.md"]
    assert "299" in result.answer


def test_hindi_question_answered_from_kb() -> None:
    """3. Hindi question retrieves relevant chunk and answers in Hindi."""
    retriever = _MockRetriever(
        [
            RetrievedChunk(
                content="AC Inspection & Diagnosis: ₹399. Jet-Pump Foam Servicing: ₹699.",
                source="price_list.md",
                score=0.84,
                chunk_index=2,
            )
        ]
    )
    generator = _MockGenerator(
        KnowledgeAgentAnswer(
            answer="AC inspection ka mock charge ₹399 hai aur jet-pump servicing ₹699 hai.",
            is_grounded=True,
        )
    )
    agent = KnowledgeAgent(retriever=retriever, generator=generator, similarity_threshold=0.65)

    result = agent.answer_question("AC ki inspection aur servicing ka charge kitna hai?")

    assert result.answered is True
    assert result.requires_human is False
    assert result.sources == ["price_list.md"]
    assert "399" in result.answer


def test_no_relevant_documents_escalates_to_human() -> None:
    """4. Empty retrieval results escalate to human without calling LLM."""
    retriever = _MockRetriever([])
    generator = _MockGenerator(
        KnowledgeAgentAnswer(answer="Should not be called", is_grounded=True)
    )
    agent = KnowledgeAgent(retriever=retriever, generator=generator, similarity_threshold=0.65)

    result = agent.answer_question("Do you repair commercial walk-in freezers?")

    assert generator.called is False
    assert result.answered is False
    assert result.requires_human is True
    assert result.sources == []
    assert result.escalation_reason is not None


def test_irrelevant_retrieved_documents_below_threshold_escalates() -> None:
    """5. Chunks below similarity threshold are rejected and escalated."""
    retriever = _MockRetriever(
        [
            RetrievedChunk(
                content="Technicians operate between 09:00 and 20:00.",
                source="faq.md",
                score=0.32,
                chunk_index=0,
            )
        ]
    )
    generator = _MockGenerator(
        KnowledgeAgentAnswer(answer="Should not be called", is_grounded=True)
    )
    agent = KnowledgeAgent(retriever=retriever, generator=generator, similarity_threshold=0.65)

    result = agent.answer_question("Can I buy a new washing machine from you?")

    assert generator.called is False
    assert result.answered is False
    assert result.requires_human is True
    assert result.sources == []
    assert "0.65" in (result.escalation_reason or "")


def test_information_absent_from_kb_escalates_even_when_chunks_returned() -> None:
    """6. Question with missing KB info escalates rather than using general knowledge."""
    retriever = _MockRetriever(
        [
            RetrievedChunk(
                content="Microwave Inspection: ₹249. Magnetron Replacement: ₹2,100.",
                source="price_list.md",
                score=0.72,
                chunk_index=3,
            )
        ]
    )
    generator = _MockGenerator(
        KnowledgeAgentAnswer(
            answer="That detail is not in our knowledge base. Escalating to a human agent.",
            is_grounded=False,
            escalation_reason="Glass turntable plate replacement price is not in price_list.md.",
        )
    )
    agent = KnowledgeAgent(retriever=retriever, generator=generator, similarity_threshold=0.65)

    result = agent.answer_question("What is the cost of a microwave glass plate?")

    assert result.answered is False
    assert result.requires_human is True
    assert result.sources == []
    assert "not in price_list.md" in (result.escalation_reason or "")


def test_unsupported_warranty_or_policy_question_escalates() -> None:
    """7. Unsupported warranty/policy question escalates instead of fabricating policy."""
    retriever = _MockRetriever(
        [
            RetrievedChunk(
                content="We provide a 30-day service warranty covering the specific component replaced.",
                source="faq.md",
                score=0.81,
                chunk_index=4,
            )
        ]
    )
    generator = _MockGenerator(
        KnowledgeAgentAnswer(
            answer="Our policy only covers a 30-day service warranty; I will escalate your request for extended warranty options.",
            is_grounded=False,
            escalation_reason="Extended 5-year warranty is not defined in faq.md.",
        )
    )
    agent = KnowledgeAgent(retriever=retriever, generator=generator, similarity_threshold=0.65)

    result = agent.answer_question("Do you offer a 5-year extended warranty plan?")

    assert result.answered is False
    assert result.requires_human is True
    assert result.sources == []
    assert "warranty" in (result.escalation_reason or "").lower()


def test_llm_api_failure_escalates_gracefully() -> None:
    """8. LLM/API exception is caught and escalated to human."""
    retriever = _MockRetriever(
        [
            RetrievedChunk(
                content="We accept UPI, cash, and cards.",
                source="faq.md",
                score=0.85,
                chunk_index=3,
            )
        ]
    )
    failing_chain = RunnableLambda(lambda _: (_ for _ in ()).throw(RuntimeError("Gemini 503")))
    generator = LangChainKnowledgeGenerator(chain=failing_chain)
    agent = KnowledgeAgent(retriever=retriever, generator=generator, similarity_threshold=0.65)

    result = agent.answer_question("Can I pay by UPI?")

    assert result.answered is False
    assert result.requires_human is True
    assert "Gemini 503" in (result.escalation_reason or "")


def test_empty_customer_question_escalates() -> None:
    """9. Empty or whitespace-only question escalates safely."""
    retriever = _MockRetriever([])
    generator = _MockGenerator(
        KnowledgeAgentAnswer(answer="Unused", is_grounded=True)
    )
    agent = KnowledgeAgent(retriever=retriever, generator=generator)

    result = agent.answer_question("   ")

    assert result.answered is False
    assert result.requires_human is True
    assert result.escalation_reason == "Empty customer question."
    assert retriever.queries == []


def test_multiple_retrieved_chunks_from_different_documents() -> None:
    """10. Multiple chunks from faq.md and price_list.md are combined and cited."""
    retriever = _MockRetriever(
        [
            RetrievedChunk(
                content="A technician inspects the appliance and shares the estimate before repair.",
                source="faq.md",
                score=0.88,
                chunk_index=2,
            ),
            RetrievedChunk(
                content="Refrigerator Inspection & Diagnosis: ₹299 (adjusted against repair charges).",
                source="price_list.md",
                score=0.91,
                chunk_index=1,
            ),
        ]
    )
    generator = _MockGenerator(
        KnowledgeAgentAnswer(
            answer="A technician inspects your refrigerator first for ₹299 (adjusted if repair is approved).",
            is_grounded=True,
        )
    )
    agent = KnowledgeAgent(retriever=retriever, generator=generator, similarity_threshold=0.65)

    result = agent.answer_question("How does refrigerator inspection and pricing work?")

    assert result.answered is True
    assert result.requires_human is False
    assert result.sources == ["faq.md", "price_list.md"]
    assert len(result.retrieved_chunks) == 2


def test_unrelated_product_price_declines_without_human_escalation() -> None:
    """11. Price query for an unrelated product informs customer directly without escalating."""
    retriever = _MockRetriever([])
    generator = _MockGenerator(
        KnowledgeAgentAnswer(answer="Should not be called", is_grounded=True)
    )
    agent = KnowledgeAgent(retriever=retriever, generator=generator, similarity_threshold=0.65)

    result = agent.answer_question("What is the price of laptop screen repair?")

    assert generator.called is False
    assert result.answered is True
    assert result.requires_human is False
    assert result.escalation_reason is None
    assert "do not offer" in result.answer.lower()


def test_unrelated_product_with_ungrounded_llm_still_declines_without_escalation() -> None:
    """12. Unrelated product query with ungrounded LLM output still avoids human escalation."""
    retriever = _MockRetriever(
        [
            RetrievedChunk(
                content="Control Board (PCB) Repair: Starting at ₹1,500.",
                source="price_list.md",
                score=0.71,
                chunk_index=3,
            )
        ]
    )
    generator = _MockGenerator(
        KnowledgeAgentAnswer(
            answer="Not in KB.",
            is_grounded=False,
            escalation_reason="No phone repair price.",
        )
    )
    agent = KnowledgeAgent(retriever=retriever, generator=generator, similarity_threshold=0.65)

    result = agent.answer_question("How much is phone screen replacement?")

    assert result.answered is True
    assert result.requires_human is False
    assert "do not offer" in result.answer.lower()
