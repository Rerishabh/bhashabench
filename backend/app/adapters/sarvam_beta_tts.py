"""REST text-to-speech adapter for a preview Sarvam model, configured through the environment.

The model and endpoint come from constructor arguments or the SARVAM_BETA_TTS_MODEL
and SARVAM_BETA_TTS_URL environment variables. The API key is read from the
SARVAM_API_KEY process environment variable on every call; no ``.env`` file is loaded.

``timeout_s`` configures only the ``httpx.Client`` created by the adapter. An injected
client keeps its own timeout configuration, which takes precedence. httpx limits each
connect, read, write and pool wait separately; it is not a total deadline.
"""

import base64
import os
import time
from typing import Any
from urllib.parse import urlsplit

import httpx
from sarvamai.core.api_error import ApiError

from .base import ProviderError, TTSResult
from .sarvam_stt import classify_exception, elapsed_ms, optional_str, provider_error


DEFAULT_ENDPOINT_URL = "https://api.sarvam.ai/text-to-speech"
MAX_TEXT_LENGTH = 500


class SarvamBetaTTSAdapter:
    """Synthesize speech over REST; failures are returned, not raised."""

    def __init__(
        self,
        model: str | None = None,
        endpoint_url: str | None = None,
        speaker: str | None = None,
        output_audio_codec: str = "wav",
        speech_sample_rate: int = 22050,
        timeout_s: float = 90.0,
        client: httpx.Client | None = None,
        public_model_alias: str = "sarvam-latest-tts",
    ) -> None:
        self.model = (model or os.environ.get("SARVAM_BETA_TTS_MODEL") or "").strip()
        self.endpoint_url = (
            endpoint_url or os.environ.get("SARVAM_BETA_TTS_URL") or ""
        ).strip() or DEFAULT_ENDPOINT_URL
        self.speaker = speaker
        self.output_audio_codec = output_audio_codec
        self.speech_sample_rate = speech_sample_rate
        self.timeout_s = timeout_s
        self.public_model_alias = public_model_alias
        self._owns_client = client is None
        self.client = client if client is not None else httpx.Client(timeout=timeout_s)

    def close(self) -> None:
        """Close the HTTP client if the adapter created it."""
        if self._owns_client:
            self.client.close()

    def synthesize(self, text: str, *, language: str, voice: str | None = None) -> TTSResult:
        speaker = voice or self.speaker
        api_key = (os.environ.get("SARVAM_API_KEY") or "").strip()
        if not api_key:
            error = ProviderError(
                kind="authentication",
                status_code=None,
                message="SARVAM_API_KEY is required to use the Sarvam adapter.",
                retryable=False,
            )
            return self._result(speaker, latency_ms=0.0, error=error)
        invalid_reason = self._validate(text, speaker)
        if invalid_reason:
            error = ProviderError(kind="invalid_request", status_code=None, message=invalid_reason, retryable=False)
            return self._result(speaker, latency_ms=0.0, error=error)

        started = time.perf_counter()
        try:
            # Redirects are refused so the key header is never forwarded to another host.
            response = self.client.post(
                self.endpoint_url,
                headers={"api-subscription-key": api_key, "Content-Type": "application/json"},
                json={
                    "text": text,
                    "language_code": language,
                    "model": self.model,
                    "speaker": speaker,
                    "output_audio_codec": self.output_audio_codec,
                    "speech_sample_rate": self.speech_sample_rate,
                },
                follow_redirects=False,
            )
        except httpx.TimeoutException:
            return self._result(speaker, elapsed_ms(started), error=provider_error("timeout"))
        except httpx.RequestError:
            return self._result(speaker, elapsed_ms(started), error=provider_error("connection"))
        except Exception as exception:
            return self._result(speaker, elapsed_ms(started), error=classify_exception(exception))
        latency_ms = elapsed_ms(started)

        if not response.is_success:
            error = classify_exception(ApiError(status_code=response.status_code))
            return self._result(speaker, latency_ms, error=error)
        try:
            data = response.json()
        except ValueError:
            data = None
        if not isinstance(data, dict):
            return self._result(speaker, latency_ms, error=provider_error("invalid_response"))

        audios = data.get("audios")
        audio_count = len(audios) if isinstance(audios, list) else 0
        audio = None
        # Only the first item is decoded: each WAV item may carry its own header.
        if audio_count and isinstance(audios[0], str):
            try:
                audio = base64.b64decode(audios[0], validate=True)
            except ValueError:
                pass
        sensitive = self._sensitive_values(api_key)
        request_id = optional_str(data.get("request_id"))
        return self._result(
            speaker,
            latency_ms,
            audio=audio or None,
            request_id=request_id if request_id and self._is_safe(request_id, sensitive) else None,
            audio_count=audio_count,
            warnings=self._sanitize_warnings(data.get("warnings"), sensitive),
            error=None if audio else provider_error("invalid_response"),
        )

    def _validate(self, text: str, speaker: str | None) -> str | None:
        if not self.model:
            return "A TTS model must be configured."
        if not speaker or not speaker.strip():
            return "A speaker must be configured or passed as the voice."
        if not text.strip():
            return "Text must not be empty."
        if len(text) > MAX_TEXT_LENGTH:
            return f"Text must not exceed {MAX_TEXT_LENGTH} characters."
        if self.output_audio_codec == "opus" and self.speech_sample_rate == 22050:
            return "The opus codec does not support a 22050 Hz sample rate."
        return None

    def _sensitive_values(self, api_key: str) -> list[str]:
        values = [api_key, self.model, self.endpoint_url, urlsplit(self.endpoint_url).netloc]
        return [value.casefold() for value in values if value]

    @staticmethod
    def _is_safe(value: str, sensitive: list[str]) -> bool:
        folded = value.casefold()
        return not any(item in folded for item in ("http://", "https://", *sensitive))

    def _sanitize_warnings(self, warnings: Any, sensitive: list[str]) -> list[str]:
        # Only plain strings can be checked reliably, so anything else is omitted.
        if isinstance(warnings, str):
            warnings = [warnings]
        if not isinstance(warnings, list):
            return []
        return [item for item in warnings if isinstance(item, str) and self._is_safe(item, sensitive)]

    def _result(
        self,
        speaker: str | None,
        latency_ms: float,
        audio: bytes | None = None,
        request_id: str | None = None,
        audio_count: int = 0,
        warnings: list[str] | None = None,
        error: ProviderError | None = None,
    ) -> TTSResult:
        metadata = {
            "request_id": request_id,
            "model": self.public_model_alias,
            "speaker": speaker,
            "audio_count": audio_count,
            "warnings": warnings or [],
        }
        return TTSResult(
            audio=audio,
            audio_format=self.output_audio_codec,
            sample_rate_hz=self.speech_sample_rate,
            latency_ms=latency_ms,
            metadata=metadata,
            error=error,
        )
