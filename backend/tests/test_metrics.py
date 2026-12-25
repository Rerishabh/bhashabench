import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.adapters import sarvam_llm
from app.main import app
from app.metrics.evaluator import (
    calculate_cer,
    calculate_wer,
    code_switch_accuracy,
    entity_accuracy,
    evaluate_pair,
    extract_numbers,
    normalize_text,
    numeric_accuracy,
)


@pytest.mark.parametrize(
    ("reference", "hypothesis", "expected"),
    [
        ("hello world", "hello world", 0.0),
        ("hello world", "", 1.0),
        ("hello world", "hello there", 0.5),
        ("hello", "hello extra words", 2.0),
        ("", "hello", 1.0),
        ("", "", 0.0),
    ],
)
def test_calculate_wer(reference, hypothesis, expected):
    assert calculate_wer(reference, hypothesis) == expected


@pytest.mark.parametrize(
    ("reference", "hypothesis", "expected"),
    [
        ("cat", "cat", 0.0),
        ("cat", "cut", pytest.approx(1 / 3)),
        ("cat", "cart", pytest.approx(1 / 3)),
        ("cart", "cat", pytest.approx(1 / 4)),
        ("नमस्ते", "नमस्ते", 0.0),
        ("नमस्ते", "नमस्त", pytest.approx(1 / 6)),
        ("", "", 0.0),
        ("", "x", 1.0),
    ],
)
def test_calculate_cer(reference, hypothesis, expected):
    assert calculate_cer(reference, hypothesis) == expected


@pytest.mark.parametrize(
    ("reference", "hypothesis", "expected"),
    [
        ("2 10", "10 2", 1.0),
        ("Total 3.50", "Total 3.5", 1.0),
        ("Amount 1,5", "Amount 1.50", 1.0),
        ("2 10", "2", pytest.approx(2 / 3)),
        ("2", "3", 0.0),
        ("7 7 8", "7 8 8", pytest.approx(2 / 3)),
        ("no numbers", "", 1.0),
        ("", "", 1.0),
    ],
)
def test_numeric_accuracy(reference, hypothesis, expected):
    assert numeric_accuracy(reference, hypothesis) == expected


@pytest.mark.parametrize(
    ("expected_entities", "predicted_entities", "expected_score"),
    [
        (["Delhi"], ["Delhi"], 1.0),
        (["New Delhi"], ["Delhi"], 0.0),
        (["New  Delhi!", "new delhi"], ["NEW DELHI", "New Delhi"], 1.0),
        (["New Delhi", "Mumbai"], ["New Delhi", "Pune"], 0.5),
        (["Delhi", "Mumbai"], ["Delhi"], pytest.approx(2 / 3)),
        (["Delhi", "Delhi"], ["Delhi"], pytest.approx(2 / 3)),
        (["Delhi"], ["Mumbai"], 0.0),
        ([], [], 1.0),
        (["Delhi"], [], 0.0),
    ],
)
def test_entity_accuracy(expected_entities, predicted_entities, expected_score):
    assert entity_accuracy(expected_entities, predicted_entities) == expected_score


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("1,000", ["1000"]),
        ("1,234,567.25", ["1234567.25"]),
        ("1,23,456.50", ["123456.5"]),
        ("12345678901234567890", ["12345678901234567890"]),
        ("1.00000000000000000000000000000000001", ["1.00000000000000000000000000000000001"]),
        ("₹1,50,000", ["150000"]),
        ("Rs.1,50,000 Rs500 INR2,000", ["150000", "500", "2000"]),
        ("१,५०,०००", ["150000"]),
        ("-007.500 and -0.0", ["-7.5", "0"]),
        ("1,5", ["1.5"]),
        ("1,2,3", ["1", "2", "3"]),
        ("1, 000", ["1", "0"]),
        ("98765-43210", ["98765", "43210"]),
        ("1,000kg", []),
    ],
)
def test_extract_numbers(text, expected):
    assert sorted(extract_numbers(text).elements()) == sorted(expected)


def test_numeric_accuracy_distinguishes_long_numbers():
    assert numeric_accuracy("12345678901234567890", "12345678901234567890") == 1.0
    assert numeric_accuracy("12345678901234567890", "12345678901234567891") == 0.0


def test_numeric_accuracy_penalizes_hallucinated_numbers():
    assert numeric_accuracy("Pay 500", "Pay 500 and 900") == pytest.approx(2 / 3)
    assert numeric_accuracy("no numbers", "900") == 0.0


def test_entity_accuracy_preserves_phrase_boundaries():
    assert entity_accuracy(["New Delhi", "Mumbai"], ["New Mumbai", "Delhi"]) < 1.0


@pytest.mark.parametrize(
    ("expected_entities", "predicted_entities", "expected_score"),
    [
        (None, None, None),
        (None, [], None),
        ([], None, None),
        (None, ["Delhi"], None),
        (["Delhi"], None, None),
        ([], [], 1.0),
        (["New Delhi", "Mumbai"], ["New Delhi"], pytest.approx(2 / 3)),
    ],
)
def test_evaluate_pair_entity_rules(expected_entities, predicted_entities, expected_score):
    result = evaluate_pair("text", "text", expected_entities, predicted_entities)

    assert result["entity_accuracy"] == expected_score


@pytest.mark.parametrize(
    ("reference", "hypothesis", "expected"),
    [
        ("Kal meeting hai", "Kal meeting hai", 1.0),
        ("Kal meeting hai", "मुझे कल मिलना है", 0.0),
        ("hello world", "another sentence", 1.0),
        ("नमस्ते दुनिया", "आपका स्वागत है", 1.0),
        ("", "", 1.0),
        ("hello", "", 0.0),
        ("中文だけ", "日本語のみ", 1.0),
        ("中文だけ", "hello", 0.0),
    ],
)
def test_code_switch_accuracy(reference, hypothesis, expected):
    score = code_switch_accuracy(reference, hypothesis)
    assert score == expected
    assert 0.0 <= score <= 1.0


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("  hello\t world  ", "hello world"),
        ("Hello, WORLD!", "hello world"),
        ("मुझे   दिल्ली, जाना है।", "मुझे दिल्ली जाना है"),
        ("Meet at 3.50!", "meet at 3.50"),
        ("", ""),
    ],
)
def test_normalize_text(text, expected):
    assert normalize_text(text) == expected


def test_evaluate_pair_returns_transparent_independent_metrics():
    result = evaluate_pair(
        "Kal meeting 3 hai",
        "Kal meeting 3 hai",
        expected_entities=["Kal"],
        predicted_entities=["Kal"],
    )

    assert result == {
        "wer": 0.0,
        "cer": 0.0,
        "numeric_accuracy": 1.0,
        "entity_accuracy": 1.0,
        "code_switch_accuracy": 1.0,
    }
    assert set(result) == {
        "wer",
        "cer",
        "numeric_accuracy",
        "entity_accuracy",
        "code_switch_accuracy",
    }


def test_fastapi_health_and_evaluation_endpoints():
    client = TestClient(app)

    health_response = client.get("/health")
    assert health_response.status_code == 200
    assert health_response.json() == {"status": "ok", "project": "BhashaBench"}

    evaluation_response = client.post(
        "/api/evaluate",
        json={
            "reference": "Kal meeting hai tomorrow",
            "hypothesis": "Kal meeting hai tomorrow",
            "expected_entities": [],
            "predicted_entities": [],
        },
    )
    assert evaluation_response.status_code == 200
    assert set(evaluation_response.json()) == {
        "wer",
        "cer",
        "numeric_accuracy",
        "entity_accuracy",
        "code_switch_accuracy",
    }
    assert evaluation_response.json() == {
        "wer": 0.0,
        "cer": 0.0,
        "numeric_accuracy": 1.0,
        "entity_accuracy": 1.0,
        "code_switch_accuracy": 1.0,
    }


@pytest.mark.parametrize(
    "payload",
    [
        {"reference": "only reference"},
        {"reference": 10, "hypothesis": "text"},
        {"reference": "text", "hypothesis": "text", "expected_entities": [3]},
    ],
)
def test_fastapi_rejects_invalid_evaluation_requests(payload):
    response = TestClient(app).post("/api/evaluate", json=payload)
    assert response.status_code == 422


def test_fastapi_rejects_unknown_fields():
    response = TestClient(app).post(
        "/api/evaluate",
        json={"reference": "text", "hypothesis": "text", "expected_entites": []},
    )

    assert response.status_code == 422


@pytest.mark.parametrize("field", ["reference", "hypothesis"])
def test_fastapi_bounds_text_length(field):
    client = TestClient(app)
    payload = {"reference": "a", "hypothesis": "a"}

    assert client.post("/api/evaluate", json={**payload, field: "a" * 10_000}).status_code == 200
    assert client.post("/api/evaluate", json={**payload, field: "a" * 10_001}).status_code == 422


def test_fastapi_returns_null_entity_accuracy_when_lists_are_omitted():
    response = TestClient(app).post("/api/evaluate", json={"reference": "text", "hypothesis": "text"})

    assert response.status_code == 200
    assert response.json()["entity_accuracy"] is None


@pytest.fixture(autouse=True)
def isolate_dotenv(monkeypatch):
    monkeypatch.setattr(sarvam_llm, "load_dotenv", lambda *args, **kwargs: False)


def test_sarvam_adapter_uses_sdk_model_and_response(monkeypatch):
    calls = {}

    class FakeCompletions:
        def __call__(self, **kwargs):
            calls.update(kwargs)
            return type(
                "Response",
                (),
                {"choices": [type("Choice", (), {"message": type("Message", (), {"content": "नमस्ते"})()})()]},
            )()

    class FakeSarvamAI:
        def __init__(self, *, api_subscription_key):
            calls["api_subscription_key"] = api_subscription_key
            self.chat = type("Chat", (), {"completions": FakeCompletions()})()

    monkeypatch.setattr(sarvam_llm, "SarvamAI", FakeSarvamAI)
    monkeypatch.setenv("SARVAM_API_KEY", "test-secret")
    monkeypatch.delenv("SARVAM_CHAT_MODEL", raising=False)

    adapter = sarvam_llm.SarvamLLMAdapter()

    assert adapter.generate("Say hello") == "नमस्ते"
    assert calls == {
        "api_subscription_key": "test-secret",
        "model": "sarvam-105b-conversations",
        "messages": [{"role": "user", "content": "Say hello"}],
    }


def test_sarvam_adapter_uses_configured_model(monkeypatch):
    monkeypatch.setattr(sarvam_llm, "SarvamAI", lambda **kwargs: object())
    monkeypatch.setenv("SARVAM_API_KEY", "configured-secret")
    monkeypatch.setenv("SARVAM_CHAT_MODEL", "custom-model")

    adapter = sarvam_llm.SarvamLLMAdapter()

    assert adapter.model == "custom-model"


def test_sarvam_adapter_requires_api_key(monkeypatch):
    monkeypatch.delenv("SARVAM_API_KEY", raising=False)

    with pytest.raises(ValueError, match="SARVAM_API_KEY"):
        sarvam_llm.SarvamLLMAdapter()


def test_sarvam_adapter_sanitizes_sdk_errors(monkeypatch):
    secret = "never-show-this-secret"

    class FakeCompletions:
        def __call__(self, **kwargs):
            raise RuntimeError(f"SDK failed with {secret}")

    class FakeSarvamAI:
        def __init__(self, **kwargs):
            self.chat = type("Chat", (), {"completions": FakeCompletions()})()

    monkeypatch.setattr(sarvam_llm, "SarvamAI", FakeSarvamAI)
    monkeypatch.setenv("SARVAM_API_KEY", secret)

    with pytest.raises(RuntimeError, match="Sarvam chat completion failed") as error:
        sarvam_llm.SarvamLLMAdapter().generate("hello")
    assert secret not in str(error.value)


def test_benchmark_dataset_is_valid_jsonl_with_unique_ids_and_required_coverage():
    dataset_path = Path(__file__).resolve().parents[2] / "datasets" / "hindi_english_switch.jsonl"
    records = [json.loads(line) for line in dataset_path.read_text(encoding="utf-8").splitlines()]

    assert len(records) >= 20
    assert len({record["id"] for record in records}) == len(records)
    for record in records:
        assert set(record) == {"id", "input", "expected_text", "expected_entities", "category"}
        assert all(isinstance(record[field], str) for field in ("id", "input", "expected_text", "category"))
        assert isinstance(record["expected_entities"], list)
        assert record["input"]
        assert record["expected_text"]

    dataset_text = dataset_path.read_text(encoding="utf-8")
    assert "₹" in dataset_text
    assert "3.75" in dataset_text
    assert "98765-43210" in dataset_text
    assert "मुझे कल दिल्ली जाना है" in dataset_text