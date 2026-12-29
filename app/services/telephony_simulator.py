"""Telephony provider interface and terminal-based call simulator."""

from __future__ import annotations

from collections import deque
from typing import Callable, Optional, Protocol, Sequence


class TelephonyProvider(Protocol):
    """Abstract interface for outbound telephony providers (e.g. Simulator, Twilio)."""

    def ring(self, phone: str) -> bool:
        """Attempt to reach the customer; return True if answered, False otherwise."""
        ...

    def prompt_input(self, prompt_text: str) -> Optional[str]:
        """Deliver a prompt and return the customer's key/text input."""
        ...

    def play_message(self, message: str) -> None:
        """Deliver a closing or informational message to the customer."""
        ...


class SimulatedTelephonyProvider:
    """Terminal-based telephony simulator supporting interactive and scripted modes."""

    def __init__(
        self,
        answered: bool = True,
        scripted_inputs: Optional[Sequence[str]] = None,
        output_fn: Optional[Callable[[str], None]] = None,
        input_fn: Optional[Callable[[str], str]] = None,
    ) -> None:
        self._answered = answered
        self._scripted_inputs: Optional[deque[str]] = (
            deque(scripted_inputs) if scripted_inputs is not None else None
        )
        self._output_fn = output_fn or print
        self._input_fn = input_fn or input

    def ring(self, phone: str) -> bool:
        """Simulate ringing the customer's phone."""
        self._output_fn(f"[SIMULATOR] Dialing {phone}... Ringing...")
        if self._answered:
            self._output_fn("[SIMULATOR] Call answered.")
            return True
        self._output_fn("[SIMULATOR] No answer.")
        return False

    def prompt_input(self, prompt_text: str) -> Optional[str]:
        """Print the system prompt and read either scripted or terminal input."""
        self._output_fn(f"[AGENT]: {prompt_text}")
        if self._scripted_inputs is not None:
            if not self._scripted_inputs:
                return None
            value = self._scripted_inputs.popleft()
            self._output_fn(f"[CUSTOMER]: {value}")
            return value

        raw = self._input_fn("[CUSTOMER] Enter key (or 'opt_out'): ")
        return raw.strip()

    def play_message(self, message: str) -> None:
        """Output a system message to the simulated call channel."""
        self._output_fn(f"[AGENT]: {message}")
