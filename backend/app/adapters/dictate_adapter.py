"""Dictate adapter for recordings of up to 30 seconds, and transcript checks.

Contract: ``client.dictate.transcribe`` (``POST /v2/dictate``). A response has two texts:
``transcript``, the words that speech recognition heard, and ``text``, the finished version.
"""

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
import time
from typing import Any

from app.metrics.evaluator import evaluate_pair
from app.metrics.schema import EvaluationRecord
from app.phase1_workflow import Evaluation

from .base import ProviderError
from .sarvam_common import (
    call_error,
    error_request_id,
    has_response,
    invalid_request,
    request_options,
    resolve_client,
    to_plain,
)
from .sarvam_stt import elapsed_ms, optional_str, provider_error


LANGUAGES = frozenset(
    {
        "auto", "as-IN", "bn-IN", "brx-IN", "doi-IN", "en-IN", "gu-IN", "hi-IN", "kn-IN", "kok-IN", "ks-IN", "mai-IN",
        "ml-IN", "mni-IN", "mr-IN", "ne-IN", "or-IN", "pa-IN", "sa-IN", "sat-IN", "sd-IN", "ta-IN", "te-IN", "ur-IN",
    }
)
MODES = ("transcribe", "verbatim", "translit", "codemix")


@dataclass(frozen=True)
class DictateResult:
    """Outcome of one Dictate call.

    ``transcript`` and ``text`` are None on failure. An empty transcript is a success: no
    speech was heard. ``degraded`` in ``metadata`` says why the finishing step failed; then
    ``text`` is only a copy of ``transcript``.
    """

    transcript: str | None
    text: str | None
    latency_ms: float
    metadata: Mapping[str, Any]
    error: ProviderError | None
    execution_mode: str


class DictateAdapter:
    """Transcribe recordings with Dictate; failures are returned, not raised.

    Options are left out of the request when None or empty, because the API rejects empty
    parts. ``timeout_s`` limits each connect, read and write separately, not the whole call.
    """

    def __init__(
        self,
        mode: str = "transcribe",
        style: Mapping[str, Any] | None = None,
        output_rules: str | None = None,
        model: str | None = None,
        max_retries: int = 0,
        timeout_s: float = 60.0,
        client: Any | None = None,
        execution_mode: str | None = None,
    ) -> None:
        self.mode = mode
        self.style = style
        self.output_rules = output_rules
        self.model = model
        self.max_retries = max_retries
        self.timeout_s = timeout_s
        self.client, self.execution_mode = resolve_client(client, execution_mode)

    def transcribe(
        self,
        audio: bytes,
        *,
        filename: str,
        content_type: str,
        language: str | None = None,
        vocabulary: Sequence[Mapping[str, Any]] = (),
        context: Mapping[str, Any] | None = None,
    ) -> DictateResult:
        """Transcribe ``audio``. ``language`` may be ``auto``; ``od-IN`` is sent as Dictate's ``or-IN``.

        ``vocabulary`` entries need a ``word`` and may have ``sounds_like`` and ``description``.
        ``context`` may have ``text`` and ``reference``.
        """
        language_code = "or-IN" if language == "od-IN" else language
        metadata: dict[str, Any] = {
            "request_id": None,
            "model": self.model,
            "mode": self.mode,
            "language": language_code,
            "detected_language": None,
            "degraded": None,
            "corrections": None,
            "usage": None,
            "output": None,
        }

        def result(
            latency_ms: float,
            transcript: str | None = None,
            text: str | None = None,
            error: ProviderError | None = None,
        ) -> DictateResult:
            return DictateResult(transcript, text, latency_ms, metadata, error, self.execution_mode)

        if not audio:
            return result(0.0, error=invalid_request("The audio must not be empty."))
        if language_code is not None and language_code not in LANGUAGES:
            return result(0.0, error=invalid_request("The language is not supported by Dictate."))
        if self.mode not in MODES:
            return result(0.0, error=invalid_request("Unsupported value for mode."))

        options = {
            "language_code": language_code,
            "style": self.style,
            "vocabulary": list(vocabulary),
            "context": context,
            "output_rules": self.output_rules,
            "model": self.model,
        }
        started = time.perf_counter()
        try:
            response = self.client.dictate.transcribe(
                file=(filename, audio, content_type),
                mode=self.mode,
                request_options=request_options(self.max_retries, self.timeout_s),
                **{name: value for name, value in options.items() if value},
            )
        except Exception as exception:
            metadata["request_id"] = error_request_id(exception)
            return result(elapsed_ms(started), error=call_error(exception))
        latency_ms = elapsed_ms(started)

        data = to_plain(response) or {}
        metadata["request_id"] = optional_str(data.get("request_id"))
        metadata["model"] = optional_str(data.get("model")) or self.model
        metadata["detected_language"] = optional_str(data.get("language_code"))
        metadata["degraded"] = optional_str(data.get("degraded"))
        for name in ("corrections", "usage", "output"):
            metadata[name] = data.get(name)
        if (metadata["degraded"] or "").startswith("asr_"):
            # Answered with HTTP 200, but scoring the text would blame the model for a service failure.
            message = "Dictate could not recognize the speech."
            return result(latency_ms, error=ProviderError("invalid_response", None, message, True))
        transcript, text = data.get("transcript"), data.get("text")
        if not isinstance(transcript, str) or not isinstance(text, str):
            return result(latency_ms, error=provider_error("invalid_response"))
        return result(latency_ms, transcript, text)


def evaluate_dictation(input_id: str, reference: str, result: DictateResult, *, language: str) -> Evaluation | None:
    """Score a Dictate result, or return None for a live call that Sarvam never answered.

    ``wer``, ``cer`` and ``numeric_*`` compare ``transcript`` with ``reference``. The same
    names with ``text_`` compare the finished text, and are left out if it is degraded.
    Both error rates also count formatting, such as ``₹1499`` for ``1499 रुपये``. The scores
    describe text only, not the quality of the audio.
    """
    if result.execution_mode == "live" and not has_response(result.error):
        return None
    # The numeric metrics know Odia as od-IN.
    language = "od-IN" if language == "or-IN" else language
    metadata = result.metadata
    metrics: dict[str, Any] = {
        "model": metadata["model"],
        "latency_ms": result.latency_ms,
        "request_id": metadata["request_id"],
        "degraded": metadata["degraded"],
        "usage": metadata["usage"],
        "error_kind": result.error.kind if result.error else None,
    }
    checks: dict[str, bool] = {}
    texts = {}
    if result.error is None:
        texts = {"": result.transcript} if metadata["degraded"] else {"": result.transcript, "text_": result.text}
    for prefix, text in texts.items():
        scores = evaluate_pair(reference, text, language=language)
        metrics |= {
            prefix + name: value
            for name, value in scores.items()
            if name in ("wer", "cer") or name.startswith("numeric_")
        }
        checks[f"{prefix}numeric_exact_match"] = scores["numeric_exact_match"]
    record = EvaluationRecord(
        product="dictate",
        capability="transcribe",
        input_id=input_id,
        language=language,
        evaluation_type="transcription_accuracy",
        metrics=metrics,
        status="failed" if result.error else "completed",
        evidence_path=None,
        mode=result.execution_mode,
    )
    evidence = {
        "reference": reference,
        "transcript": result.transcript,
        "text": result.text,
        "metadata": dict(metadata),
        "latency_ms": result.latency_ms,
        "error": asdict(result.error) if result.error else None,
    }
    return Evaluation(record, evidence, checks)
