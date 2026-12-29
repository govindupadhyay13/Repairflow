"""LangChain-based Gemini structured extraction client for Level 3 Detail Agent."""

from __future__ import annotations

import json
from typing import Optional, Protocol

from langchain_core.runnables import Runnable
from langchain_google_genai import ChatGoogleGenerativeAI

from app.config import settings
from app.prompts.detail_prompts import DETAIL_EXTRACTION_PROMPT
from app.schemas.customer import Language
from app.schemas.details import RepairDetails
from app.schemas.state import ConversationTurn, CustomerChoice


class DetailExtractor(Protocol):
    """Protocol for extracting structured RepairDetails from customer messages."""

    def extract(
        self,
        customer_message: str,
        language: Language,
        current_choice: Optional[CustomerChoice],
        previous_details: RepairDetails,
        conversation_history: list[ConversationTurn],
    ) -> RepairDetails:
        """Extract and return validated RepairDetails."""
        ...


class LangChainDetailExtractor:
    """Uses LangChain + Google Gemini with structured Pydantic output."""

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
                "GEMINI_API_KEY is not configured. Set it in .env or inject a mock extractor."
            )

        llm = ChatGoogleGenerativeAI(
            model=self._model_name,
            google_api_key=self._api_key,
            temperature=self._temperature,
        )
        structured_llm = llm.with_structured_output(RepairDetails)
        self._chain = DETAIL_EXTRACTION_PROMPT | structured_llm
        return self._chain

    def extract(
        self,
        customer_message: str,
        language: Language,
        current_choice: Optional[CustomerChoice],
        previous_details: RepairDetails,
        conversation_history: list[ConversationTurn],
    ) -> RepairDetails:
        """Invoke the LangChain runnable and validate output as RepairDetails."""
        history_text = "\n".join(
            f"{turn.role}: {turn.content}" for turn in conversation_history[-6:]
        ) or "(none)"

        raw_result = self._get_chain().invoke(
            {
                "language": language.value,
                "current_choice": current_choice.value if current_choice else "none",
                "previous_details": json.dumps(
                    previous_details.model_dump(mode="json"), ensure_ascii=False
                ),
                "conversation_history": history_text,
                "customer_message": customer_message,
            }
        )

        if isinstance(raw_result, RepairDetails):
            return raw_result
        return RepairDetails.model_validate(raw_result)
