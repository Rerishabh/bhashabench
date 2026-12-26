import base64
import dataclasses
import json

import httpx
import pytest

from app.adapters.sarvam_beta_tts import DEFAULT_ENDPOINT_URL, SarvamBetaTTSAdapter


KEY = "dummy-key"
MODEL = "dummy-beta-model"
SPEAKER = "dummy_speaker"
ENDPOINT = "https://beta.example.invalid/dummy-tts"
AUDIO_BYTES = b"RIFF\x00\x01\xfffake-wav"
ENCODED_AUDIO = base64.b64encode(AUDIO_BYTES).decode("ascii")


@pytest.fixture(autouse=True)
def environment(monkeypatch):
    monkeypatch.setenv("SARVAM_API_KEY", KEY)
    monkeypatch.delenv("SARVAM_BETA_TTS_MODEL", raising=False)
    monkeypatch.delenv("SARVAM_BETA_TTS_URL", raising=False)


def make_adapter(response=None, exception=None, **kwargs):
    requests = []

    def handler(request):
        requests.append(request)
        if exception is not None:
            raise exception(f"{KEY} {MODEL} {ENDPOINT}", request=request)
        return response or httpx.Response(200, json={"request_id": "req-1", "audios": [ENCODED_AUDIO]})

    arguments = {"model": MODEL, "endpoint_url": ENDPOINT, "speaker": SPEAKER, **kwargs}
    client = httpx.Client(transport=httpx.MockTransport(handler))
    return SarvamBetaTTSAdapter(client=client, **arguments), requests


def synthesize(adapter, text="Namaste", **kwargs):
    return adapter.synthesize(text, language="hi-IN", **kwargs)


def assert_nothing_leaked(result):
    dumped = json.dumps([result.metadata, dataclasses.asdict(result.error) if result.error else None])
    for value in (KEY, MODEL, ENDPOINT, "beta.example.invalid"):
        assert value not in dumped


def test_success_sends_expected_request_and_decodes_audio():
    adapter, requests = make_adapter()

    result = synthesize(adapter)

    assert result.error is None
    assert result.audio == AUDIO_BYTES
    assert result.audio_format == "wav"
    assert result.sample_rate_hz == 22050
    assert result.latency_ms >= 0
    assert result.metadata == {
        "request_id": "req-1",
        "model": "sarvam-latest-tts",
        "speaker": SPEAKER,
        "audio_count": 1,
        "warnings": [],
    }
    assert_nothing_leaked(result)
    (request,) = requests
    assert request.method == "POST"
    assert str(request.url) == ENDPOINT
    assert request.headers["api-subscription-key"] == KEY
    assert request.headers["content-type"] == "application/json"
    assert json.loads(request.content) == {
        "text": "Namaste",
        "language_code": "hi-IN",
        "model": MODEL,
        "speaker": SPEAKER,
        "output_audio_codec": "wav",
        "speech_sample_rate": 22050,
    }


def test_custom_alias_and_voice_override():
    adapter, requests = make_adapter(public_model_alias="alias")

    result = synthesize(adapter, voice="other_speaker")

    assert result.metadata["model"] == "alias"
    assert result.metadata["speaker"] == "other_speaker"
    assert json.loads(requests[0].content)["speaker"] == "other_speaker"


def test_voice_is_enough_without_a_constructor_speaker():
    adapter, _ = make_adapter(speaker=None)

    assert synthesize(adapter, voice=SPEAKER).error is None


def test_model_and_endpoint_fall_back_to_environment(monkeypatch):
    monkeypatch.setenv("SARVAM_BETA_TTS_MODEL", MODEL)
    monkeypatch.setenv("SARVAM_BETA_TTS_URL", ENDPOINT)
    adapter, requests = make_adapter(model=None, endpoint_url=None)

    synthesize(adapter)

    assert str(requests[0].url) == ENDPOINT
    assert json.loads(requests[0].content)["model"] == MODEL


def test_endpoint_has_a_public_default():
    adapter, requests = make_adapter(endpoint_url=None)

    synthesize(adapter)

    assert str(requests[0].url) == DEFAULT_ENDPOINT_URL


def test_warnings_are_sanitized():
    warnings = [
        "Text was normalized.",
        f"Key {KEY} used",
        f"Model {MODEL.upper()} is in preview",
        f"Endpoint {ENDPOINT}",
        "Host beta.example.invalid is slow",
        "See http://docs.example.invalid",
        "See HTTPS://docs.example.invalid",
        {"detail": MODEL},
    ]
    response = httpx.Response(200, json={"request_id": MODEL, "audios": [ENCODED_AUDIO], "warnings": warnings})
    adapter, _ = make_adapter(response)

    result = synthesize(adapter)

    assert result.metadata["warnings"] == ["Text was normalized."]
    assert result.metadata["request_id"] is None
    assert_nothing_leaked(result)


@pytest.mark.parametrize("key", [None, "", "   "])
def test_missing_api_key_sends_no_request(monkeypatch, key):
    if key is None:
        monkeypatch.delenv("SARVAM_API_KEY")
    else:
        monkeypatch.setenv("SARVAM_API_KEY", key)
    adapter, requests = make_adapter()

    result = synthesize(adapter)

    assert result.audio is None
    assert result.error.kind == "authentication"
    assert result.error.status_code is None
    assert result.error.retryable is False
    assert requests == []
    assert_nothing_leaked(result)


@pytest.mark.parametrize(
    ("kwargs", "text"),
    [
        ({"model": None}, "Namaste"),
        ({"model": "  "}, "Namaste"),
        ({"speaker": None}, "Namaste"),
        ({"speaker": "  "}, "Namaste"),
        ({}, ""),
        ({}, " \n\t"),
        ({}, "a" * 501),
        ({"output_audio_codec": "opus"}, "Namaste"),
    ],
)
def test_invalid_input_sends_no_request(kwargs, text):
    adapter, requests = make_adapter(**kwargs)

    result = synthesize(adapter, text)

    assert result.audio is None
    assert result.error.kind == "invalid_request"
    assert result.error.status_code is None
    assert result.error.retryable is False
    assert requests == []
    assert_nothing_leaked(result)


@pytest.mark.parametrize(
    ("kwargs", "text"),
    [({}, "a" * 500), ({"output_audio_codec": "opus", "speech_sample_rate": 24000}, "Namaste")],
)
def test_boundary_inputs_are_accepted(kwargs, text):
    adapter, requests = make_adapter(**kwargs)

    assert synthesize(adapter, text).error is None
    assert len(requests) == 1


def test_timeout_configures_internal_client():
    adapter = SarvamBetaTTSAdapter(model=MODEL, speaker=SPEAKER)

    assert adapter.client.timeout == httpx.Timeout(90.0)
    adapter.close()
    assert adapter.client.is_closed


def test_injected_client_keeps_its_timeout_and_is_not_closed():
    client = httpx.Client(timeout=3.0)
    adapter = SarvamBetaTTSAdapter(model=MODEL, speaker=SPEAKER, timeout_s=90.0, client=client)

    adapter.close()

    assert client.timeout == httpx.Timeout(3.0)
    assert not client.is_closed


@pytest.mark.parametrize(
    ("status_code", "kind", "retryable"),
    [
        (400, "invalid_request", False),
        (401, "authentication", False),
        (402, "insufficient_credits", False),
        (403, "authentication", False),
        (404, "invalid_request", False),
        (413, "invalid_request", False),
        (415, "invalid_request", False),
        (422, "invalid_request", False),
        (429, "rate_limit", True),
        (500, "server_error", True),
        (503, "server_error", True),
    ],
)
def test_http_errors_are_classified_and_sanitized(status_code, kind, retryable):
    response = httpx.Response(status_code, json={"error": {"message": f"{KEY} {MODEL} {ENDPOINT}"}})
    adapter, requests = make_adapter(response)

    result = synthesize(adapter)

    assert result.audio is None
    assert (result.error.kind, result.error.status_code, result.error.retryable) == (kind, status_code, retryable)
    assert len(requests) == 1
    assert_nothing_leaked(result)


def test_redirect_is_not_followed():
    response = httpx.Response(307, headers={"location": "https://other.example.invalid/"})
    adapter, requests = make_adapter(response)
    adapter.client.follow_redirects = True

    result = synthesize(adapter)

    assert result.error.kind == "provider_error"
    assert len(requests) == 1


@pytest.mark.parametrize(
    ("exception", "kind"),
    [
        (httpx.TimeoutException, "timeout"),
        (httpx.ReadTimeout, "timeout"),
        (httpx.RequestError, "connection"),
        (httpx.ConnectError, "connection"),
        (httpx.TooManyRedirects, "connection"),
    ],
)
def test_network_errors_are_classified_and_sanitized(exception, kind):
    adapter, _ = make_adapter(exception=exception)

    result = synthesize(adapter)

    assert result.audio is None
    assert (result.error.kind, result.error.status_code, result.error.retryable) == (kind, None, True)
    assert_nothing_leaked(result)


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(200, content=b"not json"),
        httpx.Response(200, content=b"\xff\xfe\xfd"),
        httpx.Response(200, json=[]),
        httpx.Response(200, json={}),
        httpx.Response(200, json={"audios": []}),
        httpx.Response(200, json={"audios": "abc"}),
        httpx.Response(200, json={"audios": [None]}),
        httpx.Response(200, json={"audios": [""]}),
        httpx.Response(200, json={"audios": ["not base64!"]}),
        httpx.Response(200, json={"audios": ["\u0928\u092e"]}),
    ],
)
def test_unusable_responses(response):
    adapter, _ = make_adapter(response)

    result = synthesize(adapter)

    assert result.audio is None
    assert (result.error.kind, result.error.status_code, result.error.retryable) == ("invalid_response", None, False)
    assert_nothing_leaked(result)
