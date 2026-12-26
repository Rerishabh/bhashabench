"""Sarvam Saaras speech-to-text adapter and helpers shared by the Sarvam speech adapters.

``timeout_s`` is sent as the SDK's per-request ``timeout_in_seconds`` option, so it
also applies to injected clients. The SDK hands it to httpx, which limits each
connect, read, write and pool wait separately; it is not a total deadline.
"""

import os
import time
from collections.abc import Sequence
from typing import Any

import httpx
from sarvamai import SarvamAI
from sarvamai.core.api_error import ApiError

from .base import ProviderError, STTResult


DEFAULT_MODEL = "saaras:v4"

_ERRORS = {
    "authentication": ("Sarvam rejected the credentials or permissions.", False),
    "invalid_request": ("Sarvam rejected the request as invalid.", False),
    "insufficient_credits": ("The Sarvam account has insufficient credits.", False),
    "rate_limit": ("Sarvam rate limit exceeded.", True),
    "server_error": ("Sarvam reported a server error.", True),
    "timeout": ("The Sarvam request timed out.", True),
    "connection": ("Could not communicate with Sarvam.", True),
    "invalid_response": ("Sarvam returned an unusable response.", False),
    "provider_error": ("The Sarvam request failed.", False),
}
_STATUS_KINDS = {
    400: "invalid_request",
    401: "authentication",
    402: "insufficient_credits",
    403: "authentication",
    404: "invalid_request",
    408: "timeout",
    413: "invalid_request",
    415: "invalid_request",
    422: "invalid_request",
    429: "rate_limit",
}


def build_client() -> SarvamAI:
    """Create an SDK client from the SARVAM_API_KEY environment variable."""
    api_key = os.getenv("SARVAM_API_KEY", "").strip()
    if not api_key:
        raise ValueError("SARVAM_API_KEY is required to use the Sarvam adapter.")
    return SarvamAI(api_subscription_key=api_key)


def provider_error(kind: str, status_code: int | None = None) -> ProviderError:
    """Build an error with a fixed message, so provider details are never copied."""
    message, retryable = _ERRORS[kind]
    return ProviderError(kind=kind, status_code=status_code, message=message, retryable=retryable)


def classify_exception(exception: Exception) -> ProviderError:
    """Map an SDK or network exception to a sanitized error."""
    if isinstance(exception, ApiError) and exception.status_code is not None:
        status_code = exception.status_code
        kind = _STATUS_KINDS.get(status_code, "server_error" if 500 <= status_code < 600 else "provider_error")
        return provider_error(kind, status_code)
    if isinstance(exception, (httpx.TimeoutException, TimeoutError)):
        return provider_error("timeout")
    if isinstance(exception, (httpx.TransportError, ConnectionError)):
        return provider_error("connection")
    return provider_error("provider_error")


def elapsed_ms(started: float) -> float:
    return (time.perf_counter() - started) * 1000


def optional_str(value: Any) -> str | None:
    return value if isinstance(value, str) else None


class SarvamSTTAdapter:
    """Transcribe audio with Saaras; failures are returned, not raised."""

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        mode: str = "transcribe",
        timestamp_granularity: str | None = None,
        max_retries: int = 0,
        timeout_s: float = 30.0,
        client: Any | None = None,
    ) -> None:
        self.model = model
        self.mode = mode
        self.timestamp_granularity = timestamp_granularity
        self.max_retries = max_retries
        self.timeout_s = timeout_s
        self.client = client if client is not None else build_client()

    def transcribe(
        self,
        audio: bytes,
        *,
        filename: str,
        content_type: str,
        language: str | None = None,
        keyterms: Sequence[str] = (),
    ) -> STTResult:
        arguments: dict[str, Any] = {
            "file": (filename, audio, content_type),
            "model": self.model,
            "mode": self.mode,
            "request_options": {"max_retries": self.max_retries, "timeout_in_seconds": self.timeout_s},
        }
        if language is not None:
            arguments["language_code"] = language
        terms = [term for term in keyterms if term.strip()]
        if terms:
            arguments["keyterms"] = terms
        if self.timestamp_granularity is not None:
            arguments["timestamp_granularity"] = self.timestamp_granularity

        started = time.perf_counter()
        try:
            response = self.client.speech_to_text.transcribe(**arguments)
        except Exception as exception:
            return self._result(started, error=classify_exception(exception))

        transcript = getattr(response, "transcript", None)
        if not isinstance(transcript, str):
            return self._result(started, response, error=provider_error("invalid_response"))
        return self._result(started, response, transcript=transcript)

    def _result(
        self,
        started: float,
        response: Any = None,
        transcript: str | None = None,
        error: ProviderError | None = None,
    ) -> STTResult:
        latency_ms = elapsed_ms(started)
        probability = getattr(response, "language_probability", None)
        metadata = {
            "request_id": optional_str(getattr(response, "request_id", None)),
            "model": self.model,
            "mode": self.mode,
            "detected_language": optional_str(getattr(response, "language_code", None)),
            "language_probability": float(probability) if isinstance(probability, (int, float)) else None,
            "has_timestamps": any(getattr(response, name, None) for name in ("timestamps", "words", "segments")),
        }
        return STTResult(transcript=transcript, latency_ms=latency_ms, metadata=metadata, error=error)
