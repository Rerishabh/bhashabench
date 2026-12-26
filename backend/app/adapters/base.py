"""Provider-independent interfaces and result types for speech adapters."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol


@dataclass(frozen=True)
class ProviderError:
    """A sanitized description of a failed provider call.

    Attributes:
        kind: Stable error category, such as ``rate_limit`` or ``timeout``.
        status_code: HTTP status code, or None if no HTTP response was involved.
        message: Safe, human-readable text without request details or secrets.
        retryable: Whether repeating the same request may succeed.
    """

    kind: str
    status_code: int | None
    message: str
    retryable: bool


@dataclass(frozen=True)
class STTResult:
    """Outcome of one speech-to-text call.

    Attributes:
        transcript: Recognized text, or None if the call failed. An empty string
            is a successful call that recognized no text.
        latency_ms: Wall-clock duration of the provider call in milliseconds.
        metadata: Plain JSON-compatible details about the call.
        error: The failure, or None on success.
    """

    transcript: str | None
    latency_ms: float
    metadata: Mapping[str, Any]
    error: ProviderError | None


@dataclass(frozen=True)
class TTSResult:
    """Outcome of one text-to-speech call.

    Attributes:
        audio: Binary audio data, or None if the call failed.
        audio_format: Requested audio codec, such as ``wav`` or ``mp3``.
        sample_rate_hz: Requested sample rate in hertz.
        latency_ms: Wall-clock duration of the provider call in milliseconds.
        metadata: Plain JSON-compatible details about the call.
        error: The failure, or None on success.
    """

    audio: bytes | None
    audio_format: str
    sample_rate_hz: int
    latency_ms: float
    metadata: Mapping[str, Any]
    error: ProviderError | None


class STTAdapter(Protocol):
    """Transcribe audio with any speech-to-text provider."""

    def transcribe(
        self,
        audio: bytes,
        *,
        filename: str,
        content_type: str,
        language: str | None = None,
        keyterms: Sequence[str] = (),
    ) -> STTResult: ...


class TTSAdapter(Protocol):
    """Synthesize speech with any text-to-speech provider."""

    def synthesize(self, text: str, *, language: str, voice: str | None = None) -> TTSResult: ...
