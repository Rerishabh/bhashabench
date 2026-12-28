"""Mayura text translation adapter and deterministic translation checks.

Contract: ``client.text.translate`` (``POST /translate``) with ``mayura:v1``. The
1,000-character limit is checked in Unicode code points; the documentation does not say
how the server counts.
"""

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import time
from typing import Any

from app.metrics.evaluator import calculate_cer, calculate_wer, evaluate_pair, normalize_text

from .base import ProviderError
from .sarvam_common import (
    call_error,
    error_request_id,
    invalid_request,
    request_options,
    resolve_client,
    to_plain,
)
from .sarvam_stt import elapsed_ms, optional_str, provider_error


MODEL = "mayura:v1"
MAX_CHARACTERS = 1000
LANGUAGES = frozenset(
    {"bn-IN", "en-IN", "gu-IN", "hi-IN", "kn-IN", "ml-IN", "mr-IN", "od-IN", "pa-IN", "ta-IN", "te-IN"}
)
_OPTION_VALUES = {
    "mode": ("formal", "modern-colloquial", "classic-colloquial", "code-mixed"),
    "output_script": (None, "roman", "fully-native", "spoken-form-in-native"),
    "numerals_format": ("international", "native"),
    "speaker_gender": (None, "Male", "Female"),
}


@dataclass(frozen=True)
class TranslationResult:
    """Outcome of one translation call.

    ``translated_text`` is None on failure. ``metadata`` describes the call and holds no
    evaluation results.
    """

    source_text: str
    translated_text: str | None
    latency_ms: float
    metadata: Mapping[str, Any]
    error: ProviderError | None
    execution_mode: str


class MayuraAdapter:
    """Translate text with Mayura; failures are returned, not raised.

    ``timeout_s`` limits each connect, read and write separately, not the whole call.
    """

    def __init__(
        self,
        mode: str = "formal",
        output_script: str | None = None,
        numerals_format: str = "international",
        speaker_gender: str | None = None,
        max_retries: int = 0,
        timeout_s: float = 30.0,
        client: Any | None = None,
        execution_mode: str | None = None,
    ) -> None:
        self.options = {
            "mode": mode,
            "output_script": output_script,
            "numerals_format": numerals_format,
            "speaker_gender": speaker_gender,
        }
        self.max_retries = max_retries
        self.timeout_s = timeout_s
        self.client, self.execution_mode = resolve_client(client, execution_mode)

    def translate(self, text: str, *, source_language: str, target_language: str) -> TranslationResult:
        """Translate ``text``. ``source_language`` may be ``auto``; text over the limit is rejected, not cut."""
        metadata = {
            "request_id": None,
            "model": MODEL,
            "source_language": source_language,
            "target_language": target_language,
            "detected_source_language": None,
            **self.options,
        }

        def result(
            latency_ms: float, translated_text: str | None = None, error: ProviderError | None = None
        ) -> TranslationResult:
            return TranslationResult(text, translated_text, latency_ms, metadata, error, self.execution_mode)

        if problem := self._input_problem(text, source_language, target_language):
            return result(0.0, error=invalid_request(problem))

        started = time.perf_counter()
        try:
            response = self.client.text.translate(
                input=text,
                source_language_code=source_language,
                target_language_code=target_language,
                model=MODEL,
                request_options=request_options(self.max_retries, self.timeout_s),
                **{name: value for name, value in self.options.items() if value is not None},
            )
        except Exception as exception:
            metadata["request_id"] = error_request_id(exception)
            return result(elapsed_ms(started), error=call_error(exception))
        latency_ms = elapsed_ms(started)

        data = to_plain(response) or {}
        metadata["request_id"] = optional_str(data.get("request_id"))
        metadata["detected_source_language"] = optional_str(data.get("source_language_code"))
        translated_text = data.get("translated_text")
        if not isinstance(translated_text, str) or not translated_text.strip():
            return result(latency_ms, error=provider_error("invalid_response"))
        return result(latency_ms, translated_text)

    def _input_problem(self, text: str, source_language: str, target_language: str) -> str | None:
        if not isinstance(text, str) or not text.strip():
            return "Text must not be empty."
        if len(text) > MAX_CHARACTERS:
            return f"Text exceeds the {MAX_CHARACTERS}-character limit."
        if source_language != "auto" and source_language not in LANGUAGES:
            return "The source language is not supported by Mayura."
        if target_language not in LANGUAGES:
            return "The target language is not supported by Mayura."
        for name, value in self.options.items():
            if value not in _OPTION_VALUES[name]:
                return f"Unsupported value for {name}."
        return None


def _entities_found(expected_entities: Sequence[str], text: str) -> list[str]:
    """Return the expected entities that occur in the text as whole normalized words."""
    # Double inner spaces give every word its own pair, so adjacent repeats are all counted.
    words = f" {normalize_text(text).replace(' ', '  ')} "
    found = []
    for phrase, count in Counter(filter(None, map(normalize_text, expected_entities))).items():
        occurrences = words.count(f" {phrase.replace(' ', '  ')} ")
        found += [phrase] * min(count, occurrences)
    return found


def evaluate_translation_pair(
    source_text: str,
    translated_text: str,
    *,
    source_language: str | None,
    target_language: str,
    expected_entities: list[str] | None = None,
    predicted_entities: list[str] | None = None,
    reference_translation: str | None = None,
) -> dict[str, Any]:
    """Check a translation deterministically, using ``evaluate_pair`` on source and translation.

    - ``numeric_*`` compares dates, amounts, percentages and numbers. It says nothing about
      the rest of the meaning, so a perfect score is not semantic equivalence. Values that
      ``numeric`` cannot read, such as spoken numbers outside Telugu, can cause false
      mismatches. Native month names are read in one language only: the target, or Telugu if
      that is the source.
    - ``entity_accuracy`` needs ``expected_entities`` in the form expected in the
      translation (``हैदराबाद``, not ``Hyderabad``). Without ``predicted_entities``, the
      expected ones are looked up as whole words, so a joined suffix counts as a miss.
    - ``code_switch_accuracy`` compares scripts. A low value is normal when a translation
      changes script.
    - ``reference_wer`` and ``reference_cer`` need a ``reference_translation``. Error rates
      against the source are left out, because they are meaningless across languages.
    """
    if expected_entities is not None and predicted_entities is None:
        predicted_entities = _entities_found(expected_entities, translated_text)
    # Telugu enables spoken numbers, which matter whichever side is Telugu.
    language = source_language if source_language == "te-IN" else target_language
    metrics = evaluate_pair(source_text, translated_text, expected_entities, predicted_entities, language)
    del metrics["wer"], metrics["cer"]
    has_reference = reference_translation is not None
    metrics["reference_wer"] = calculate_wer(reference_translation, translated_text) if has_reference else None
    metrics["reference_cer"] = calculate_cer(reference_translation, translated_text) if has_reference else None
    return metrics
