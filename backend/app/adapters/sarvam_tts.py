"""Sarvam Bulbul text-to-speech adapter.

``timeout_s`` behaves as described in ``sarvam_stt``. Speaker and language values
are not validated locally; the server rejects unsupported ones.
"""

import base64
import time
from typing import Any

from .base import ProviderError, TTSResult
from .sarvam_stt import build_client, classify_exception, elapsed_ms, optional_str, provider_error


DEFAULT_MODEL = "bulbul:v3"
DEFAULT_SPEAKERS = {"bulbul:v3": "shubh", "bulbul:v4-flash": "shubh_enhi_ads"}
MAX_TEXT_LENGTH = 2_500


class SarvamTTSAdapter:
    """Synthesize speech with Bulbul; failures are returned, not raised."""

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        speaker: str | None = None,
        output_audio_codec: str = "wav",
        speech_sample_rate: int = 22050,
        max_retries: int = 0,
        timeout_s: float = 30.0,
        client: Any | None = None,
    ) -> None:
        self.model = model
        self.speaker = speaker
        self.output_audio_codec = output_audio_codec
        self.speech_sample_rate = speech_sample_rate
        self.max_retries = max_retries
        self.timeout_s = timeout_s
        self.client = client if client is not None else build_client()

    def synthesize(self, text: str, *, language: str, voice: str | None = None) -> TTSResult:
        speaker = voice or self.speaker or DEFAULT_SPEAKERS.get(self.model)
        invalid_reason = self._validate(text)
        if invalid_reason:
            error = ProviderError(kind="invalid_request", status_code=None, message=invalid_reason, retryable=False)
            return self._result(speaker, latency_ms=0.0, error=error)

        started = time.perf_counter()
        try:
            response = self.client.text_to_speech.convert(
                text=text,
                language_code=language,
                model=self.model,
                speaker=speaker,
                output_audio_codec=self.output_audio_codec,
                speech_sample_rate=self.speech_sample_rate,
                request_options={"max_retries": self.max_retries, "timeout_in_seconds": self.timeout_s},
            )
        except Exception as exception:
            return self._result(speaker, elapsed_ms(started), error=classify_exception(exception))
        latency_ms = elapsed_ms(started)

        request_id = optional_str(getattr(response, "request_id", None))
        audios = getattr(response, "audios", None)
        audio_count = len(audios) if isinstance(audios, list) else 0
        audio = None
        # Only the first item is decoded: each WAV item may carry its own header.
        if audio_count and isinstance(audios[0], str):
            try:
                audio = base64.b64decode(audios[0], validate=True)
            except ValueError:
                pass
        error = None if audio else provider_error("invalid_response")
        return self._result(speaker, latency_ms, audio or None, request_id, audio_count, error)

    def _validate(self, text: str) -> str | None:
        if self.model not in DEFAULT_SPEAKERS:
            return "Unsupported Bulbul model."
        if self.output_audio_codec == "opus" and self.speech_sample_rate == 22050:
            return "The opus codec does not support a 22050 Hz sample rate."
        if not text.strip():
            return "Text must not be empty."
        if len(text) > MAX_TEXT_LENGTH:
            return f"Text must not exceed {MAX_TEXT_LENGTH} characters."
        return None

    def _result(
        self,
        speaker: str | None,
        latency_ms: float,
        audio: bytes | None = None,
        request_id: str | None = None,
        audio_count: int = 0,
        error: ProviderError | None = None,
    ) -> TTSResult:
        metadata = {"request_id": request_id, "model": self.model, "speaker": speaker, "audio_count": audio_count}
        return TTSResult(
            audio=audio,
            audio_format=self.output_audio_codec,
            sample_rate_hz=self.speech_sample_rate,
            latency_ms=latency_ms,
            metadata=metadata,
            error=error,
        )
