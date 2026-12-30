"""Deterministic test doubles for offline CLI simulation (no live LLM or vector DB)."""

from __future__ import annotations

from typing import Optional

from app.schemas import (
    ApplianceType,
    KnowledgeAgentAnswer,
    RepairDetails,
    RetrievedChunk,
)


def _infer_problem_and_type(message: str) -> tuple[Optional[ApplianceType], str]:
    lower = message.lower()
    if "washing machine" in lower or "washer" in lower:
        return ApplianceType.WASHING_MACHINE, message.strip()
    if "refrigerator" in lower or "fridge" in lower:
        return ApplianceType.REFRIGERATOR, message.strip()
    if "microwave" in lower:
        return ApplianceType.MICROWAVE, message.strip()
    if "ac" in lower or "air conditioner" in lower:
        return ApplianceType.AIR_CONDITIONER, message.strip()
    return None, message.strip()


class OfflineDemoExtractor:
    """Deterministic extractor used only in `deterministic` CLI simulation mode."""

    def extract(
        self,
        customer_message: str,
        language: str,
        current_choice: str,
        previous_details: Optional[RepairDetails],
        conversation_history: list[dict[str, str]],
    ) -> RepairDetails:
        del language, current_choice, conversation_history
        lower = customer_message.lower()
        app_type, problem = _infer_problem_and_type(customer_message)

        landmark = previous_details.address_landmark if previous_details else None
        for marker in ("near ", "opposite ", "behind "):
            if marker in lower:
                idx = lower.index(marker)
                snippet = customer_message[idx:].split(",")[0].strip()
                if snippet:
                    landmark = snippet
                    break

        slot = previous_details.preferred_time_slot if previous_details else None
        for candidate in ("09:00-11:00", "11:00-13:00", "13:00-15:00", "14:00-16:00", "15:00-17:00", "16:00-18:00", "17:00-19:00", "18:00-20:00"):
            if candidate in lower:
                slot = candidate
                break
        if slot is None:
            for phrase, mapped in (
                ("1:00pm - 3pm", "13:00-15:00"),
                ("1pm - 3pm", "13:00-15:00"),
                ("1pm-3pm", "13:00-15:00"),
                ("1pm to 3pm", "13:00-15:00"),
                ("2pm - 4pm", "14:00-16:00"),
                ("2pm-4pm", "14:00-16:00"),
                ("2pm to 4pm", "14:00-16:00"),
            ):
                if phrase in lower:
                    slot = mapped
                    break
        if slot is None:
            for word, label in (("morning", "Morning"), ("afternoon", "Afternoon"), ("evening", "Evening")):
                if word in lower:
                    slot = label
                    break

        missing: list[str] = []
        if not problem:
            missing.append("appliance_problem")
        if not landmark:
            missing.append("address_landmark")
        if not slot:
            missing.append("preferred_time_slot")

        return RepairDetails(
            appliance_type=app_type or (previous_details.appliance_type if previous_details else None),
            appliance_problem=problem or (previous_details.appliance_problem if previous_details else None),
            address_landmark=landmark,
            preferred_time_slot=slot,
            available_on_appointment_date=True,
            needs_clarification=bool(missing),
            missing_fields=missing,
            clarification_reason=(
                f"Missing required detail(s): {', '.join(missing)}" if missing else None
            ),
        )


class OfflineDemoRetriever:
    """Deterministic retriever used only in `deterministic` CLI simulation mode."""

    def retrieve(self, query: str, top_k: Optional[int] = None) -> list[RetrievedChunk]:
        del top_k
        lower = query.lower()
        if "warranty" in lower:
            return [
                RetrievedChunk(
                    content="We provide a 30-day service warranty covering the replaced part.",
                    source="faq.md",
                    score=0.82,
                )
            ]
        return []


class OfflineDemoKnowledgeGenerator:
    """Deterministic answer generator used only in `deterministic` CLI simulation mode."""

    def generate(
        self, question: str, chunks: list[RetrievedChunk]
    ) -> KnowledgeAgentAnswer:
        if not chunks or "5-year" in question.lower():
            return KnowledgeAgentAnswer(
                answer="Requested information is not available in our policy; escalating to human.",
                is_grounded=False,
                escalation_reason="Policy or pricing is not defined in the knowledge base.",
            )
        return KnowledgeAgentAnswer(
            answer="We offer a 30-day service warranty on the replaced component.",
            is_grounded=True,
        )
