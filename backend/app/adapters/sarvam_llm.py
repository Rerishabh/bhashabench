"""Sarvam chat-completion adapter, independent of the evaluation engine."""

import os
from pathlib import Path

from dotenv import load_dotenv
from sarvamai import SarvamAI


DEFAULT_MODEL = "sarvam-105b-conversations"


class SarvamLLMAdapter:
    """Generate text through Sarvam's official SDK without exposing credentials."""

    def __init__(self) -> None:
        load_dotenv(Path(__file__).resolve().parents[2] / ".env")
        api_key = os.getenv("SARVAM_API_KEY", "").strip()
        if not api_key:
            raise ValueError("SARVAM_API_KEY is required to use the Sarvam adapter.")

        self.model = os.getenv("SARVAM_CHAT_MODEL", "").strip() or DEFAULT_MODEL
        self.client = SarvamAI(api_subscription_key=api_key)

    def generate(self, prompt: str) -> str:
        """Return the assistant response, replacing SDK errors with a safe message."""
        try:
            response = self.client.chat.completions(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
            )
            content = response.choices[0].message.content
            if not isinstance(content, str):
                raise ValueError("The Sarvam response did not contain text.")
            return content
        except Exception:
            raise RuntimeError("Sarvam chat completion failed.") from None