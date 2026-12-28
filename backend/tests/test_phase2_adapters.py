"""Offline tests of the Token Factory and Dictate adapters.

The real SDK runs against an in-memory transport, so its request and response handling is covered.
"""

import json
from types import SimpleNamespace
import typing

import httpx
import pytest
from sarvamai import SarvamAI
from sarvamai.types import DictateLanguageCode, DictateMode, V2ModelIds

from app.adapters import dictate_adapter, token_factory_adapter
from app.adapters.dictate_adapter import DictateAdapter, evaluate_dictation
from app.adapters.token_factory_adapter import MODELS, TokenFactoryAdapter, evaluate_completion
from app.metrics.schema import EvaluationRecord


KEY = "dummy-key"
REFERENCE = "मेरा order 28 December को आएगा, total ₹1,499 है।"
ANSWER = "मेरा ऑर्डर 28 दिसंबर को आएगा, कुल ₹1499 है।"
USAGE = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}


def completion(content=ANSWER, finish_reason="stop", **changes):
    message = {"role": "assistant", "content": content}
    return {
        "id": "cmpl-1", "object": "chat.completion", "created": 1, "model": "m-snapshot", "usage": USAGE,
        "choices": [{"index": 0, "finish_reason": finish_reason, "message": message}],
    } | changes


def dictation(**changes):
    return {
        "request_id": "req-1", "model": "dictate-snapshot", "transcript": "order 28 December को ₹1499",
        "text": "Order 28 दिसंबर को ₹1,499.", "language_code": "hi-IN", "corrections": [], "degraded": None,
        "usage": {"audio_duration_s": 2.5, "words": 5, "llm_input_tokens": 9, "llm_output_tokens": 4},
    } | changes


def fake_client(answer):
    """Return a real SDK client and its requests. ``answer`` is a JSON body, response or exception."""
    requests = []

    def handle(request):
        request.read()
        requests.append(request)
        if isinstance(answer, Exception):
            raise answer
        return answer if isinstance(answer, httpx.Response) else httpx.Response(200, json=answer)

    transport = httpx.Client(transport=httpx.MockTransport(handle))
    return SarvamAI(api_subscription_key=KEY, httpx_client=transport), requests


def complete(answer, execution_mode=None, **options):
    client, requests = fake_client(answer)
    adapter = TokenFactoryAdapter(client=client, execution_mode=execution_mode, **options)
    return adapter.complete("prompt", "gemma4"), requests


def dictate(answer, execution_mode=None, language="hi-IN", **options):
    client, requests = fake_client(answer)
    adapter = DictateAdapter(client=client, execution_mode=execution_mode, **options)
    return adapter.transcribe(b"audio", filename="a.wav", content_type="audio/wav", language=language), requests


# --- Contract ---


def literals(union):
    return set(typing.get_args(typing.get_args(union)[0]))


def test_constants_match_the_installed_sdk():
    assert (len(MODELS), set(MODELS)) == (11, literals(V2ModelIds))
    assert dictate_adapter.LANGUAGES == literals(DictateLanguageCode)
    assert set(dictate_adapter.MODES) == literals(DictateMode)


# --- Token Factory ---


def test_completion_request_and_result():
    result, (request,) = complete(completion(), seed=7, response_format={"type": "json_object"})

    assert request.url.path == "/v2/chat/completions"
    assert json.loads(request.content) == {
        "messages": [{"role": "user", "content": "prompt"}], "model": "gemma4", "temperature": 0.0,
        "max_tokens": 2048, "seed": 7, "response_format": {"type": "json_object"},
    }
    assert (result.text, result.error, result.execution_mode) == (ANSWER, None, "offline_fixture")
    assert result.latency_ms > 0
    assert (result.metadata["request_id"], result.metadata["finish_reason"]) == ("cmpl-1", "stop")
    assert result.metadata["response_model"] == "m-snapshot"
    assert result.metadata["usage"]["total_tokens"] == 15


def test_unset_completion_options_are_omitted():
    _, (request,) = complete(completion(), temperature=None, max_tokens=None)

    assert set(json.loads(request.content)) == {"messages", "model"}


def test_missing_usage_stays_none():
    result, _ = complete(completion(usage=None))

    assert (result.error, result.metadata["usage"]) == (None, None)


@pytest.mark.parametrize("prompt, model", [("", "gemma4"), (" \n", "gemma4"), ("prompt", " ")])
def test_empty_prompt_or_model_is_rejected_locally(prompt, model):
    client, requests = fake_client(completion())
    result = TokenFactoryAdapter(client=client).complete(prompt, model)

    assert (result.error.kind, result.error.status_code, requests) == ("invalid_request", None, [])


@pytest.mark.parametrize("answer", [completion(content=None), completion(content=" "), completion(choices=[]), {}])
def test_completion_without_text_is_a_failure(answer):
    result, _ = complete(answer)

    assert (result.text, result.error.kind) == (None, "invalid_response")


def test_answer_lost_to_the_token_limit_is_explained():
    result, _ = complete(completion(content=None, finish_reason="length"))

    assert result.error.kind == "invalid_response"
    assert "max_tokens" in result.error.message
    assert result.metadata["usage"]["completion_tokens"] == 5


def test_list_models():
    data = [{"id": name, "object": "model", "created": 1, "owned_by": "x"} for name in ("gemma4", "new-model")]
    client, requests = fake_client({"object": "list", "data": data})
    listing = TokenFactoryAdapter(client=client).list_models()

    assert (listing.models, listing.error) == (("gemma4", "new-model"), None)
    assert [request.url.path for request in requests] == ["/v2/models"]


@pytest.mark.parametrize(
    "answer, kind", [({"object": "list"}, "invalid_response"), (httpx.ConnectError("x"), "connection")]
)
def test_failed_model_listing(answer, kind):
    listing = TokenFactoryAdapter(client=fake_client(answer)[0]).list_models()

    assert (listing.models, listing.error.kind) == (None, kind)


def test_compare_skips_unlisted_models_and_continues_after_failures():
    def handle(request):
        model = json.loads(request.content)["model"]
        called.append(model)
        return httpx.Response(404, json={"error": {}}) if model == "glm5.3" else httpx.Response(200, json=completion())

    called = []
    transport = httpx.Client(transport=httpx.MockTransport(handle))
    client = SarvamAI(api_subscription_key=KEY, httpx_client=transport)
    models = ["glm5.3", "kimi-k3.1-pro", "gemma4"]
    results = list(TokenFactoryAdapter(client=client).compare("prompt", models, {"glm5.3", "gemma4"}))

    assert called == ["glm5.3", "gemma4"]
    assert [result.model for result in results] == models
    assert [result.error and (result.error.kind, result.error.status_code) for result in results] == [
        ("model_unavailable", 404), ("model_unavailable", None), None,
    ]


def test_completion_record_has_numeric_scores():
    result, _ = complete(completion())
    evaluation = evaluate_completion("p1", result, language="hi-IN", reference=REFERENCE)
    record = evaluation.record

    assert EvaluationRecord.from_json(record.to_json()) == record
    assert (record.product, record.status, record.mode) == ("token_factory", "completed", "offline_fixture")
    assert record.metrics["numeric_f1"] == 1.0
    assert record.metrics["numeric_hypothesis_entities"] == {"DATE:12-28": 1, "INR:1499": 1}
    assert (record.metrics["model"], record.metrics["request_id"]) == ("gemma4", "cmpl-1")
    assert (record.metrics["latency_ms"], record.metrics["usage"]["total_tokens"]) == (result.latency_ms, 15)
    assert evaluation.checks == {"numeric_exact_match": True}
    assert evaluation.evidence["text"] == ANSWER
    # Error rates against the reference would be meaningless for a rewritten text.
    assert "wer" not in record.metrics


def test_changed_amount_fails_the_check():
    result, _ = complete(completion("28 दिसंबर, ₹1,500"))
    evaluation = evaluate_completion("p1", result, language="hi-IN", reference=REFERENCE)

    assert (evaluation.record.metrics["numeric_f1"], evaluation.checks) == (0.5, {"numeric_exact_match": False})


def test_completion_without_a_reference_has_no_scores():
    evaluation = evaluate_completion("p1", complete(completion())[0], language="hi-IN")

    assert (evaluation.record.evaluation_type, evaluation.checks) == ("completion", {})
    assert not any(name.startswith("numeric_") for name in evaluation.record.metrics)


# --- Dictate ---


def test_dictate_request_has_only_the_given_options():
    _, (request,) = dictate(dictation(), language=None)
    body = request.content.decode("utf-8")

    assert request.url.path == "/v2/dictate"
    assert 'name="file"; filename="a.wav"' in body and "Content-Type: audio/wav" in body
    assert 'name="mode"' in body
    for name in ("language_code", "style", "vocabulary", "context", "output_rules", "model"):
        assert f'name="{name}"' not in body


def test_dictate_forwards_only_verified_arguments():
    calls = []
    client = SimpleNamespace(
        dictate=SimpleNamespace(transcribe=lambda **arguments: calls.append(arguments) or dictation())
    )
    adapter = DictateAdapter("codemix", {"preset": "clean"}, "Summarize", "dictate-v1", client=client)
    adapter.transcribe(
        b"audio", filename="a.wav", content_type="audio/wav", language="hi-IN",
        vocabulary=[{"word": "Sarvam"}], context={"text": "A call"},
    )

    assert calls == [{
        "file": ("a.wav", b"audio", "audio/wav"), "language_code": "hi-IN", "mode": "codemix",
        "style": {"preset": "clean"}, "vocabulary": [{"word": "Sarvam"}], "context": {"text": "A call"},
        "output_rules": "Summarize", "model": "dictate-v1",
        "request_options": {"max_retries": 0, "timeout_in_seconds": 60.0},
    }]


def test_dictate_result_keeps_both_texts_and_metadata():
    result, _ = dictate(dictation())

    assert (result.transcript, result.text) == (dictation()["transcript"], dictation()["text"])
    assert (result.error, result.execution_mode) == (None, "offline_fixture")
    assert (result.metadata["request_id"], result.metadata["model"]) == ("req-1", "dictate-snapshot")
    assert result.metadata["detected_language"] == "hi-IN"
    assert result.metadata["usage"]["audio_duration_s"] == 2.5


@pytest.mark.parametrize(
    "audio, language, mode",
    [(b"", "hi-IN", "transcribe"), (b"a", "fr-FR", "transcribe"), (b"a", "hi-IN", "translate")],
)
def test_invalid_dictate_input_is_rejected_locally(audio, language, mode):
    client, requests = fake_client(dictation())
    result = DictateAdapter(mode, client=client).transcribe(
        audio, filename="a.wav", content_type="audio/wav", language=language
    )

    assert (result.error.kind, result.error.status_code, requests) == ("invalid_request", None, [])


@pytest.mark.parametrize("language", ["od-IN", "or-IN"])
def test_odia_uses_the_code_of_each_side(language):
    result, (request,) = dictate(dictation(transcript="15 ଅଗଷ୍ଟ", text="15 ଅଗଷ୍ଟ"), language=language)
    evaluation = evaluate_dictation("o1", "15 August", result, language=language)

    assert "or-IN" in request.content.decode("utf-8")
    assert evaluation.record.language == "od-IN"
    assert evaluation.record.metrics["numeric_f1"] == 1.0


def test_dictation_record_scores_transcript_and_finished_text():
    result, _ = dictate(dictation(text="Order 28 दिसंबर को ₹1,500."))
    evaluation = evaluate_dictation("d1", "order 28 December को ₹1499", result, language="hi-IN")
    record = evaluation.record

    assert EvaluationRecord.from_json(record.to_json()) == record
    assert (record.product, record.status, record.mode) == ("dictate", "completed", "offline_fixture")
    assert (record.metrics["wer"], record.metrics["cer"], record.metrics["numeric_f1"]) == (0.0, 0.0, 1.0)
    assert record.metrics["text_wer"] > 0
    assert record.metrics["text_numeric_f1"] == 0.5
    assert (record.metrics["latency_ms"], record.metrics["request_id"]) == (result.latency_ms, "req-1")
    assert evaluation.checks == {"numeric_exact_match": True, "text_numeric_exact_match": False}
    assert evaluation.evidence["metadata"]["mode"] == "transcribe"


def test_failed_finishing_step_is_not_scored_as_finished_text():
    result, _ = dictate(dictation(degraded="llm_timeout", text=dictation()["transcript"]))
    metrics = evaluate_dictation("d1", REFERENCE, result, language="hi-IN").record.metrics

    assert (result.error, metrics["degraded"]) == (None, "llm_timeout")
    assert "wer" in metrics and not any(name.startswith("text_") for name in metrics)


@pytest.mark.parametrize("reason", ["asr_error", "asr_timeout"])
def test_failed_speech_recognition_is_not_scored(reason):
    result, _ = dictate(dictation(degraded=reason, transcript="", text=""))
    record = evaluate_dictation("d1", REFERENCE, result, language="hi-IN").record

    assert (result.transcript, record.status) == (None, "failed")
    assert record.metrics["degraded"] == reason
    assert "wer" not in record.metrics


def test_silence_is_a_scored_success():
    result, _ = dictate(dictation(transcript="", text=""))

    assert result.error is None
    assert evaluate_dictation("d1", REFERENCE, result, language="hi-IN").record.metrics["wer"] == 1.0


def test_dictate_response_without_texts_is_a_failure():
    result, _ = dictate({"request_id": "req-1"})

    assert (result.transcript, result.error.kind) == (None, "invalid_response")


# --- Shared behavior ---


CALLS = {
    "token_factory": (complete, lambda result: evaluate_completion("i", result, language="hi-IN", reference=REFERENCE)),
    "dictate": (dictate, lambda result: evaluate_dictation("i", REFERENCE, result, language="hi-IN")),
}


@pytest.fixture(params=CALLS)
def product(request):
    return CALLS[request.param]


@pytest.mark.parametrize(
    "status, kind, retryable",
    [
        (400, "invalid_request", False), (401, "authentication", False), (402, "insufficient_credits", False),
        (403, "authentication", False), (429, "rate_limit", True), (503, "server_error", True),
    ],
)
def test_error_answers_are_classified_and_sanitized(product, status, kind, retryable):
    call, evaluate = product
    body = {"error": {"message": f"secret {KEY} https://private.example", "code": "x", "request_id": "req-err"}}
    result, requests = call(httpx.Response(status, json=body), execution_mode="live")
    evaluation = evaluate(result)

    assert (result.error.kind, result.error.status_code, result.error.retryable) == (kind, status, retryable)
    assert len(requests) == 1
    assert (evaluation.record.status, evaluation.record.mode) == ("failed", "live")
    assert evaluation.record.metrics["request_id"] == "req-err"
    assert not any(name.startswith(("numeric_", "wer")) for name in evaluation.record.metrics)
    saved = evaluation.record.to_json() + json.dumps(evaluation.evidence) + repr(result)
    assert KEY not in saved and "private.example" not in saved


@pytest.mark.parametrize(
    "error, kind", [(httpx.ReadTimeout(f"x {KEY}"), "timeout"), (httpx.ConnectError(f"x {KEY}"), "connection")]
)
def test_unanswered_calls_never_become_live_records(product, error, kind):
    call, evaluate = product
    live, _ = call(error, execution_mode="live")
    offline, _ = call(error)

    assert live.error.kind == kind
    assert KEY not in repr(live)
    assert evaluate(live) is None
    assert (evaluate(offline).record.status, evaluate(offline).record.mode) == ("failed", "offline_fixture")


def test_mode_follows_the_client(product):
    call, evaluate = product
    answer = completion() if call is complete else dictation()

    assert evaluate(call(answer)[0]).record.mode == "offline_fixture"
    assert evaluate(call(answer, execution_mode="live")[0]).record.mode == "live"


@pytest.mark.parametrize("adapter", [TokenFactoryAdapter, DictateAdapter])
def test_real_client_needs_a_key(monkeypatch, adapter):
    monkeypatch.delenv("SARVAM_API_KEY", raising=False)

    with pytest.raises(ValueError, match="SARVAM_API_KEY is required"):
        adapter()


def test_unlisted_model_is_not_a_live_record():
    client, _ = fake_client(completion())
    adapter = TokenFactoryAdapter(client=client, execution_mode="live")
    (result,) = adapter.compare("prompt", ["gemma4"], available=())

    assert evaluate_completion("i", result, language="hi-IN") is None
    assert token_factory_adapter.has_response(result.error) is False
