import ast
import base64
import dataclasses
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import pytest
from sarvamai.core.api_error import ApiError
from sarvamai.errors import PaymentRequiredError, TooManyRequestsError

from app.adapters import sarvam_stt
from app.adapters.sarvam_stt import SarvamSTTAdapter
from app.adapters.sarvam_tts import SarvamTTSAdapter


SECRET = "sk-secret-value"
APP_DIR = Path(__file__).resolve().parents[1] / "app"
AUDIO_BYTES = b"RIFF\x00\x01\xfffake-wav"

PROVIDER_FAILURES = [
    (ApiError(status_code=400, body=SECRET), "invalid_request", 400, False),
    (ApiError(status_code=401, body=SECRET), "authentication", 401, False),
    (ApiError(status_code=403, body=SECRET), "authentication", 403, False),
    (ApiError(status_code=422, body=SECRET), "invalid_request", 422, False),
    (PaymentRequiredError(body=SECRET, headers={"api-subscription-key": SECRET}), "insufficient_credits", 402, False),
    (TooManyRequestsError(body=SECRET), "rate_limit", 429, True),
    (ApiError(status_code=500, body=SECRET), "server_error", 500, True),
    (ApiError(status_code=503, body=SECRET), "server_error", 503, True),
    (ApiError(status_code=418, body=SECRET), "provider_error", 418, False),
    (ApiError(body=SECRET), "provider_error", None, False),
    (httpx.ReadTimeout(SECRET), "timeout", None, True),
    (httpx.ConnectTimeout(SECRET), "timeout", None, True),
    (httpx.ConnectError(SECRET), "connection", None, True),
    (httpx.RemoteProtocolError(SECRET), "connection", None, True),
    (RuntimeError(SECRET), "provider_error", None, False),
]


def stt_response(**overrides):
    fields = {
        "request_id": "req-1",
        "transcript": "Kal meeting hai",
        "language_code": "hi-IN",
        "language_probability": 0.9,
        "timestamps": None,
        "words": None,
        "segments": None,
    }
    return SimpleNamespace(**{**fields, **overrides})


def tts_response(audios=None):
    if audios is None:
        audios = [base64.b64encode(AUDIO_BYTES).decode("ascii")]
    return SimpleNamespace(request_id="req-2", audios=audios)


def stt_client(response=None, side_effect=None):
    client = MagicMock()
    client.speech_to_text.transcribe.return_value = response or stt_response()
    client.speech_to_text.transcribe.side_effect = side_effect
    return client


def tts_client(response=None, side_effect=None):
    client = MagicMock()
    client.text_to_speech.convert.return_value = response or tts_response()
    client.text_to_speech.convert.side_effect = side_effect
    return client


def transcribe(adapter, **kwargs):
    return adapter.transcribe(b"audio", filename="a.wav", content_type="audio/wav", **kwargs)


def test_stt_success_returns_transcript_and_serializable_metadata():
    client = stt_client()

    result = transcribe(SarvamSTTAdapter(client=client))

    assert result.transcript == "Kal meeting hai"
    assert result.error is None
    assert result.latency_ms >= 0
    assert json.loads(json.dumps(result.metadata)) == {
        "request_id": "req-1",
        "model": "saaras:v4",
        "mode": "transcribe",
        "detected_language": "hi-IN",
        "language_probability": 0.9,
        "has_timestamps": False,
    }
    client.speech_to_text.transcribe.assert_called_once_with(
        file=("a.wav", b"audio", "audio/wav"),
        model="saaras:v4",
        mode="transcribe",
        request_options={"max_retries": 0, "timeout_in_seconds": 30.0},
    )


def test_stt_measures_latency_with_perf_counter(monkeypatch):
    ticks = iter([10.0, 10.25])
    monkeypatch.setattr(sarvam_stt.time, "perf_counter", lambda: next(ticks))

    assert transcribe(SarvamSTTAdapter(client=stt_client())).latency_ms == 250.0


@pytest.mark.parametrize("keyterms", [(), [], ["", "  "]])
def test_stt_omits_empty_keyterms(keyterms):
    client = stt_client()

    transcribe(SarvamSTTAdapter(client=client), keyterms=keyterms)

    assert "keyterms" not in client.speech_to_text.transcribe.call_args.kwargs


def test_stt_forwards_optional_arguments():
    client = stt_client(stt_response(words=[{"text": "Kal"}]))
    adapter = SarvamSTTAdapter(mode="codemix", timestamp_granularity="word", timeout_s=5.0, client=client)

    result = transcribe(adapter, language="hi-IN", keyterms=("New Delhi", ""))

    arguments = client.speech_to_text.transcribe.call_args.kwargs
    assert arguments["keyterms"] == ["New Delhi"]
    assert arguments["language_code"] == "hi-IN"
    assert arguments["mode"] == "codemix"
    assert arguments["timestamp_granularity"] == "word"
    assert arguments["request_options"] == {"max_retries": 0, "timeout_in_seconds": 5.0}
    assert result.metadata["has_timestamps"] is True


def test_stt_rejects_response_without_transcript():
    result = transcribe(SarvamSTTAdapter(client=stt_client(stt_response(transcript=None))))

    assert result.transcript is None
    assert result.error.kind == "invalid_response"


@pytest.mark.parametrize(("exception", "kind", "status_code", "retryable"), PROVIDER_FAILURES)
def test_stt_failures_are_classified_and_sanitized(exception, kind, status_code, retryable):
    result = transcribe(SarvamSTTAdapter(client=stt_client(side_effect=exception)), keyterms=[SECRET])

    assert result.transcript is None
    assert (result.error.kind, result.error.status_code, result.error.retryable) == (kind, status_code, retryable)
    assert SECRET not in json.dumps(dataclasses.asdict(result))


@pytest.mark.parametrize(("model", "speaker"), [("bulbul:v3", "shubh"), ("bulbul:v4-flash", "shubh_enhi_ads")])
def test_tts_success_decodes_audio_and_uses_default_speaker(model, speaker):
    client = tts_client()

    result = SarvamTTSAdapter(model=model, client=client).synthesize("Namaste", language="hi-IN")

    assert result.audio == AUDIO_BYTES
    assert result.error is None
    assert (result.audio_format, result.sample_rate_hz) == ("wav", 22050)
    assert result.latency_ms >= 0
    assert json.loads(json.dumps(result.metadata)) == {
        "request_id": "req-2",
        "model": model,
        "speaker": speaker,
        "audio_count": 1,
    }
    client.text_to_speech.convert.assert_called_once_with(
        text="Namaste",
        language_code="hi-IN",
        model=model,
        speaker=speaker,
        output_audio_codec="wav",
        speech_sample_rate=22050,
        request_options={"max_retries": 0, "timeout_in_seconds": 30.0},
    )


@pytest.mark.parametrize(
    ("configured", "voice", "expected"),
    [("priya", None, "priya"), (None, "ritu", "ritu"), ("priya", "ritu", "ritu")],
)
def test_tts_explicit_speaker_overrides_default(configured, voice, expected):
    client = tts_client()

    result = SarvamTTSAdapter(speaker=configured, client=client).synthesize("Hi", language="en-IN", voice=voice)

    assert client.text_to_speech.convert.call_args.kwargs["speaker"] == expected
    assert result.metadata["speaker"] == expected


def test_tts_forwards_codec_and_sample_rate():
    client = tts_client()
    adapter = SarvamTTSAdapter(output_audio_codec="opus", speech_sample_rate=48000, client=client)

    result = adapter.synthesize("Hi", language="en-IN")

    arguments = client.text_to_speech.convert.call_args.kwargs
    assert (arguments["output_audio_codec"], arguments["speech_sample_rate"]) == ("opus", 48000)
    assert (result.audio_format, result.sample_rate_hz) == ("opus", 48000)


def test_tts_decodes_only_the_first_audio_item():
    audios = [base64.b64encode(item).decode("ascii") for item in (b"first", b"second")]

    result = SarvamTTSAdapter(client=tts_client(tts_response(audios))).synthesize("Hi", language="en-IN")

    assert result.audio == b"first"
    assert result.metadata["audio_count"] == 2


@pytest.mark.parametrize("audios", [[], [""], ["not base64!"], ["abc"], ["é"], [None]])
def test_tts_rejects_missing_or_malformed_audio(audios):
    result = SarvamTTSAdapter(client=tts_client(tts_response(audios))).synthesize("Hi", language="en-IN")

    assert result.audio is None
    assert result.error.kind == "invalid_response"
    assert result.metadata["audio_count"] == len(audios)


def test_tts_rejects_response_without_audios():
    client = tts_client(SimpleNamespace(request_id="req-2"))

    result = SarvamTTSAdapter(client=client).synthesize("Hi", language="en-IN")

    assert result.audio is None
    assert result.error.kind == "invalid_response"


@pytest.mark.parametrize(
    ("options", "text"),
    [
        ({}, ""),
        ({}, " \n\t "),
        ({}, "a" * 2_501),
        ({"output_audio_codec": "opus"}, "Hi"),
        ({"model": "bulbul:v1"}, "Hi"),
    ],
)
def test_tts_invalid_input_makes_no_request(options, text):
    client = tts_client()

    result = SarvamTTSAdapter(client=client, **options).synthesize(text, language="en-IN")

    assert result.audio is None
    assert (result.error.kind, result.error.retryable) == ("invalid_request", False)
    client.text_to_speech.convert.assert_not_called()


def test_tts_accepts_text_at_the_length_limit():
    result = SarvamTTSAdapter(client=tts_client()).synthesize("a" * 2_500, language="en-IN")

    assert result.error is None


@pytest.mark.parametrize(("exception", "kind", "status_code", "retryable"), PROVIDER_FAILURES)
def test_tts_failures_are_classified_and_sanitized(exception, kind, status_code, retryable):
    result = SarvamTTSAdapter(client=tts_client(side_effect=exception)).synthesize(SECRET, language="en-IN")

    assert result.audio is None
    assert (result.error.kind, result.error.status_code, result.error.retryable) == (kind, status_code, retryable)
    assert SECRET not in repr(result)
    assert json.dumps(result.metadata)


@pytest.mark.parametrize("adapter_class", [SarvamSTTAdapter, SarvamTTSAdapter])
def test_adapter_requires_api_key_without_injected_client(monkeypatch, adapter_class):
    monkeypatch.delenv("SARVAM_API_KEY", raising=False)

    with pytest.raises(ValueError, match="SARVAM_API_KEY"):
        adapter_class()


@pytest.mark.parametrize("adapter_class", [SarvamSTTAdapter, SarvamTTSAdapter])
def test_adapter_builds_client_from_environment(monkeypatch, adapter_class):
    sdk = MagicMock()
    monkeypatch.setattr(sarvam_stt, "SarvamAI", sdk)
    monkeypatch.setenv("SARVAM_API_KEY", "test-key")

    adapter = adapter_class()

    sdk.assert_called_once_with(api_subscription_key="test-key")
    assert adapter.client is sdk.return_value


@pytest.mark.parametrize("result_class", ["ProviderError", "STTResult", "TTSResult"])
def test_result_types_are_frozen_dataclasses(result_class):
    from app.adapters import base

    assert getattr(base, result_class).__dataclass_params__.frozen


def imported_modules(path):
    modules = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            modules.extend(f"{node.module or ''}.{alias.name}" for alias in node.names)
    return modules


def test_base_interfaces_do_not_import_sarvam():
    assert not any("sarvam" in module for module in imported_modules(APP_DIR / "adapters" / "base.py"))


@pytest.mark.parametrize("path", sorted((APP_DIR / "metrics").glob("*.py")), ids=lambda path: path.name)
def test_metrics_engine_is_provider_independent(path):
    for module in imported_modules(path):
        assert "sarvam" not in module
        assert "adapters" not in module
