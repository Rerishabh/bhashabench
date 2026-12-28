"""Offline Phase 1 tests. The real SDK runs against an in-memory transport; all responses are synthetic."""

import ast
from dataclasses import asdict, replace
import json
from pathlib import Path

import httpx
import pytest
from sarvamai import SarvamAI

from app.adapters import sarvam_common
from app.adapters.base import STTResult
from app.adapters.document_ai_adapter import (
    DocumentAIAdapter,
    document_blocks,
    document_tables,
    evaluate_document_extraction,
    schema_problem,
    validate_extracted_fields,
)
from app.adapters.mayura_adapter import LANGUAGES, MayuraAdapter, evaluate_translation_pair
from app.adapters.prism_adapter import (
    QUESTIONS,
    EvaluationQuestion,
    PrismAdapter,
    RoutingPolicy,
    acceptable_probability,
    evaluate_routing,
    question_problem,
    route,
)
from app.metrics.schema import EvaluationRecord, EvaluationRecordError, load_records, save_records
from app.phase1_workflow import (
    evaluate_extraction,
    evaluate_transcription,
    evaluate_translation,
    judge,
    save_run,
)
from scripts import run_phase1_fixtures


APP = Path(__file__).resolve().parents[1] / "app"
KEY = "dummy-key"


class FakeServer:
    """Return queued responses in order and keep every request."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests = []
        self.client = SarvamAI(
            api_subscription_key=KEY, httpx_client=httpx.Client(transport=httpx.MockTransport(self.handle))
        )

    def handle(self, request):
        request.read()
        self.requests.append(request)
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response if isinstance(response, httpx.Response) else httpx.Response(200, json=response)

    def body(self, index=0):
        return json.loads(self.requests[index].content)


def api_error(status, message="secret detail"):
    return httpx.Response(status, json={"error": {"message": message, "code": "x", "request_id": "req-err"}})


ERRORS = [
    (400, "invalid_request", False),
    (402, "insufficient_credits", False),
    (403, "authentication", False),
    (422, "invalid_request", False),
    (429, "rate_limit", True),
    (503, "server_error", True),
]


# --- EvaluationRecord ---


def make_record(**changes):
    return EvaluationRecord(
        **{
            "product": "mayura", "capability": "translate", "input_id": "T1", "language": "hi-IN",
            "evaluation_type": "translation_preservation", "metrics": {"numeric_f1": 1.0, "note": "₹५"},
            "status": "completed", "evidence_path": None, "mode": "offline_fixture",
        }
        | changes
    )


@pytest.mark.parametrize("mode", ["live", "offline_fixture", "imported"])
def test_record_round_trips(mode):
    record = make_record(mode=mode)
    assert EvaluationRecord.from_dict(record.to_dict()) == record
    assert EvaluationRecord.from_json(record.to_json()) == record
    assert "₹५" in record.to_json()


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"mode": "mock"}, "mode"),
        ({"mode": None}, "mode"),
        ({"product": ""}, "product"),
        ({"input_id": " "}, "input_id"),
        ({"status": None}, "status"),
        ({"language": ""}, "language"),
        ({"metrics": None}, "metrics"),
        ({"metrics": {"x": float("nan")}}, "metrics"),
        ({"metrics": {"x": {1}}}, "metrics"),
        ({"metrics": {1: "x"}}, "metrics"),
        ({"metrics": {"x": (1, 2)}}, "metrics"),
    ],
)
def test_invalid_records_are_rejected(changes, message):
    with pytest.raises(EvaluationRecordError, match=message):
        make_record(**changes)


def test_missing_and_unknown_fields_are_rejected():
    data = make_record().to_dict()
    with pytest.raises(EvaluationRecordError, match="unknown fields: extra"):
        EvaluationRecord.from_dict(data | {"extra": 1})
    del data["mode"]
    with pytest.raises(EvaluationRecordError, match="missing fields: mode"):
        EvaluationRecord.from_dict(data)


def test_records_file_round_trips(tmp_path):
    records = [make_record(), make_record(input_id="T2", language=None)]
    save_records(tmp_path / "new" / "run.json", records)
    assert load_records(tmp_path / "new" / "run.json") == records


@pytest.mark.parametrize(
    "content, message",
    [
        ("{broken", "invalid JSON"),
        ("", "invalid JSON"),
        ('{"records": []}', "array"),
        ("[1]", "record 0"),
        ('[{"product": "x"}]', "record 0: missing fields"),
    ],
)
def test_malformed_files_are_reported(tmp_path, content, message):
    path = tmp_path / "run.json"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(EvaluationRecordError, match=f"run.json: .*{message}"):
        load_records(path)


def test_undecodable_file_is_reported(tmp_path):
    path = tmp_path / "run.json"
    path.write_bytes(b"\xff\xfe\xff")
    with pytest.raises(EvaluationRecordError, match="run.json"):
        load_records(path)


# --- Shared adapter behavior ---


def test_injected_clients_are_fixtures_unless_declared_live(monkeypatch):
    client = FakeServer().client
    assert MayuraAdapter(client=client).execution_mode == "offline_fixture"
    assert PrismAdapter(client=client, execution_mode="live").execution_mode == "live"
    with pytest.raises(ValueError):
        DocumentAIAdapter(client=client, execution_mode="imported")
    with pytest.raises(ValueError):
        MayuraAdapter(execution_mode="offline_fixture")

    monkeypatch.setattr(sarvam_common, "build_client", lambda: client)
    assert MayuraAdapter().execution_mode == "live"


@pytest.mark.parametrize("adapter", [MayuraAdapter, DocumentAIAdapter, PrismAdapter])
def test_missing_key_is_an_error(monkeypatch, adapter):
    monkeypatch.delenv("SARVAM_API_KEY", raising=False)
    with pytest.raises(ValueError, match="SARVAM_API_KEY"):
        adapter()


def test_schema_and_metrics_do_not_import_adapters_or_the_sdk():
    for path in (APP / "metrics").glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = [alias.name for alias in node.names] if isinstance(node, ast.Import) else []
            if isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            assert not any("sarvam" in name or "adapters" in name for name in names)


# --- Mayura ---


TRANSLATED = {"request_id": "req-1", "translated_text": "₹1,499 दें", "source_language_code": "en-IN"}


def translate(server, text="Pay ₹1499", source="en-IN", target="hi-IN", **options):
    return MayuraAdapter(client=server.client, **options).translate(
        text, source_language=source, target_language=target
    )


def test_translation_request_and_response():
    server = FakeServer(TRANSLATED)
    result = translate(server, source="auto", mode="code-mixed", output_script="roman", speaker_gender="Female")

    request = server.requests[0]
    assert (request.method, request.url.path) == ("POST", "/translate")
    assert request.headers["api-subscription-key"] == KEY
    assert server.body() == {
        "input": "Pay ₹1499", "source_language_code": "auto", "target_language_code": "hi-IN", "model": "mayura:v1",
        "mode": "code-mixed", "output_script": "roman", "speaker_gender": "Female", "numerals_format": "international",
    }
    assert result.error is None
    assert result.translated_text == "₹1,499 दें"
    assert result.metadata["request_id"] == "req-1"
    assert result.metadata["detected_source_language"] == "en-IN"
    assert result.execution_mode == "offline_fixture"
    json.dumps(asdict(result))


def test_unset_options_are_not_sent():
    server = FakeServer(TRANSLATED)
    translate(server)
    assert not {"output_script", "speaker_gender"} & server.body().keys()


@pytest.mark.parametrize("language", sorted(LANGUAGES))
def test_every_documented_language_is_accepted(language):
    assert translate(FakeServer(TRANSLATED), target=language).error is None


def test_character_limit():
    server = FakeServer(TRANSLATED)
    assert translate(server, "अ" * 1000).error is None
    assert len(server.body()["input"]) == 1000

    result = translate(server, "अ" * 1001)
    assert result.error.kind == "invalid_request"
    assert result.translated_text is None
    assert len(server.requests) == 1


@pytest.mark.parametrize(
    "arguments",
    [
        {"text": " \n"}, {"source": "fr-FR"}, {"target": "as-IN"}, {"target": "auto"}, {"mode": "casual"},
        {"output_script": "latin"}, {"numerals_format": "roman"}, {"speaker_gender": "male"},
    ],
)
def test_invalid_translation_input_is_not_sent(arguments):
    server = FakeServer()
    assert translate(server, **arguments).error.kind == "invalid_request"
    assert not server.requests


@pytest.mark.parametrize(
    "response",
    [
        {"request_id": "r", "source_language_code": "en-IN"},
        TRANSLATED | {"translated_text": None},
        TRANSLATED | {"translated_text": " "},
        httpx.Response(200, text="not json"),
    ],
)
def test_unusable_translation_is_an_error(response):
    result = translate(FakeServer(response))
    assert result.error.kind == "invalid_response"
    assert result.translated_text is None


@pytest.mark.parametrize("status, kind, retryable", ERRORS)
def test_translation_errors(status, kind, retryable):
    server = FakeServer(api_error(status, f"bad {KEY}"))
    result = translate(server)

    assert (result.error.kind, result.error.status_code, result.error.retryable) == (kind, status, retryable)
    assert result.metadata["request_id"] == "req-err"
    assert KEY not in repr(result) and "bad" not in repr(result.error)
    assert len(server.requests) == 1


def test_retries_happen_only_when_configured(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda seconds: None)
    server = FakeServer(api_error(503), TRANSLATED)
    assert translate(server, max_retries=1).error is None
    assert len(server.requests) == 2


@pytest.mark.parametrize(
    "exception, kind", [(httpx.ReadTimeout("x"), "timeout"), (httpx.ConnectError("x"), "connection")]
)
def test_translation_network_errors(exception, kind):
    assert translate(FakeServer(exception)).error.kind == kind


def test_timeout_reaches_the_transport():
    server = FakeServer(TRANSLATED)
    translate(server, timeout_s=7.0)
    assert set(server.requests[0].extensions["timeout"].values()) == {7.0}


def test_translation_scores_use_the_translated_text():
    source = "Pay ₹1499 by 28 December"
    good = evaluate_translation_pair(
        source, "डिसेंबर 28 ला ₹१,४९९ द्या", source_language="en-IN", target_language="mr-IN"
    )
    assert good["numeric_f1"] == 1.0 and good["numeric_exact_match"] is True
    assert good["entity_accuracy"] is None
    assert "wer" not in good and good["reference_wer"] is None

    bad = evaluate_translation_pair(
        source, "डिसेंबर 28 ला ₹1,999 द्या", source_language="en-IN", target_language="mr-IN"
    )
    assert bad["numeric_f1"] == 0.5 and bad["numeric_exact_match"] is False


def test_spoken_telugu_source_is_read():
    metrics = evaluate_translation_pair(
        "ఐదు వందల రూపాయలు", "₹500", source_language="te-IN", target_language="en-IN"
    )
    assert metrics["numeric_exact_match"] is True


@pytest.mark.parametrize(
    "text, expected, score",
    [
        ("Kal Ravi Hyderabad jayega", ["Ravi", "Hyderabad"], 1.0),
        ("Ravindra jayega", ["Ravi"], 0.0),
        ("रवि, दिल्ली", ["रवि", "मुंबई"], 2 / 3),
        ("Ravi Ravi", ["Ravi", "Ravi"], 1.0),
        ("New Delhi", ["New Delhi"], 1.0),
        ("Ravi", ["Ravi", "Ravi"], 2 / 3),
    ],
)
def test_expected_entities_are_looked_up_as_whole_words(text, expected, score):
    metrics = evaluate_translation_pair(
        "x", text, source_language="en-IN", target_language="hi-IN", expected_entities=expected
    )
    assert metrics["entity_accuracy"] == pytest.approx(score)


def test_reference_translation_adds_error_rates():
    metrics = evaluate_translation_pair(
        "Hello Ravi", "नमस्ते रवि", source_language="en-IN", target_language="hi-IN", reference_translation="नमस्ते राम"
    )
    assert metrics["reference_wer"] == 0.5
    assert metrics["reference_cer"] > 0


# --- Document AI ---


SCHEMA = {
    "type": "object",
    "properties": {"दिनांक": {"type": "string"}, "total": {"type": "number", "description": "Total in ₹"}},
}
JOB = {"job_id": "job-1", "status": "pending", "run_id": "run-1"}
USAGE = {"pages_total": 1}
FILE = {"filename": "f.pdf", "content_type": "application/pdf"}


def status(value, **extra):
    return {"job_id": "job-1", "status": value, "usage": USAGE, "created_at": "c", "updated_at": "u", **extra}


def extract_results(result, annotations=None, **extra):
    return {
        "job_id": "job-1", "type": "extract", "status": "completed", "usage": USAGE, "result": result,
        "annotations": annotations or {}, "version": 1, **extra,
    }


class FakeTime:
    def __init__(self):
        self.now = 0.0
        self.sleeps = []

    def clock(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


def document_adapter(server, **options):
    fake_time = FakeTime()
    adapter = DocumentAIAdapter(client=server.client, sleep=fake_time.sleep, clock=fake_time.clock, **options)
    return adapter, fake_time


def test_extract_lifecycle():
    annotations = {"total": {"confidence": 0.92, "sources": [{"page_num": 2, "bbox_norm": [0.1, 0.2, 0.3, 0.4]}]}}
    results = extract_results({"दिनांक": None, "total": 5}, annotations, source_map={"d:1": {"filename": "f.pdf"}})
    server = FakeServer(JOB, status("pending"), status("running"), status("completed"), results)
    adapter, fake_time = document_adapter(server)

    job = adapter.extract(b"%PDF", schema=SCHEMA, language="hi-IN", idempotency_key="key-1", **FILE)

    assert [(request.method, request.url.path) for request in server.requests] == [
        ("POST", "/doc-ai/v1/job/extract"),
        *[("GET", "/doc-ai/v1/job/job-1/status")] * 3,
        ("GET", "/doc-ai/v1/job/job-1/results"),
    ]
    submission = server.requests[0]
    assert json.dumps(SCHEMA, ensure_ascii=False).encode() in submission.content
    assert b'name="language"' in submission.content and b"hi-IN" in submission.content
    assert b'filename="f.pdf"' in submission.content and b"%PDF" in submission.content
    assert submission.headers["idempotency-key"] == "key-1"
    assert fake_time.sleeps == [5.0, 5.0]
    assert (job.status, job.job_id, job.error) == ("completed", "job-1", None)
    assert job.result == {"दिनांक": None, "total": 5}
    assert job.annotations == annotations
    assert job.raw["results"]["source_map"] == {"d:1": {"filename": "f.pdf"}}
    json.dumps(asdict(job))


def test_submission_is_not_a_result():
    server = FakeServer(JOB)
    job = document_adapter(server)[0].submit_extract(b"x", schema=SCHEMA, **FILE)
    assert (job.status, job.result, job.job_id) == ("submitted", None, "job-1")
    assert len(server.requests) == 1


def test_parse_keeps_order_and_tables():
    table = "<table><tr><td colspan=\"2\">₹5</td></tr></table>"
    blocks = [
        {"block_id": "b", "text": table, "layout_tag": "table", "reading_order": 2, "bbox_norm": [0, 0, 1, 1]},
        {"block_id": "a", "text": "Title", "layout_tag": "section-title", "reading_order": 1},
    ]
    documents = [{"filename": "f.pdf", "partial": True, "pages": [{"page_num": 1, "blocks": blocks}]}]
    results = {
        "job_id": "job-1", "type": "digitise", "status": "partially_completed", "usage": USAGE, "documents": documents
    }
    server = FakeServer(JOB, status("partially_completed"), results)

    job = document_adapter(server)[0].parse(b"x", output_format="md", text_type="printed", **FILE)

    assert server.requests[0].url.path == "/doc-ai/v1/job/parse"
    assert b'name="output_format"' in server.requests[0].content
    assert (job.status, job.error) == ("partially_completed", None)
    assert [block["block_id"] for block in document_blocks(job)] == ["a", "b"]
    assert [(item["text"], item["page_num"]) for item in document_tables(job)] == [(table, 1)]


@pytest.mark.parametrize("state", ["failed", "rejected"])
def test_failed_jobs_have_no_result(state):
    failure = {"code": "PAGE_LIMIT", "message": "secret detail", "retryable": True}
    server = FakeServer(JOB, status(state, error=failure))
    job = document_adapter(server)[0].extract(b"x", schema=SCHEMA, **FILE)

    assert (job.status, job.result, job.failure_code) == (state, None, "PAGE_LIMIT")
    assert (job.error.kind, job.error.retryable) == (f"job_{state}", True)
    assert "secret" not in job.error.message
    assert len(server.requests) == 2


def test_polling_timeout_can_be_resumed():
    server = FakeServer(JOB, *[status("running")] * 3, status("completed"), extract_results({"total": 1}))
    adapter, fake_time = document_adapter(server, poll_timeout_s=10)

    job = adapter.extract(b"x", schema=SCHEMA, **FILE)
    assert (job.status, job.error.kind, job.result, job.job_id) == ("timeout", "timeout", None, "job-1")
    assert fake_time.now == 10

    assert adapter.collect(job.job_id, "extract").result == {"total": 1}


@pytest.mark.parametrize(
    "responses, kind",
    [
        ([api_error(429)], "rate_limit"),
        ([{"status": "pending"}], "invalid_response"),
        ([JOB, api_error(503)], "server_error"),
        ([JOB, status("sleeping")], "invalid_response"),
        ([JOB, status("completed"), httpx.ReadTimeout("x")], "timeout"),
        ([JOB, status("completed"), {**extract_results({}), "type": "digitise", "documents": []}], "invalid_response"),
    ],
)
def test_document_request_failures(responses, kind):
    server = FakeServer(*responses)
    job = document_adapter(server)[0].extract(b"x", schema=SCHEMA, **FILE)
    assert (job.status, job.error.kind, job.result) == ("error", kind, None)
    assert not server.responses
    assert job.job_id == ("job-1" if len(responses) > 1 else None)


@pytest.mark.parametrize(
    "arguments",
    [
        {"document": b""},
        {"language": "hi"},
        {"schema": {"type": "array", "items": {"type": "string"}}},
        {"schema": {"type": "object", "properties": {}}},
        {"schema": {"type": "object", "properties": {"a": {"description": "no type"}}}},
        {"instructions": "x" * 8001},
        {"extraction_mode": "fast"},
    ],
)
def test_invalid_extract_input_is_not_sent(arguments):
    server = FakeServer()
    arguments = {"document": b"x", "schema": SCHEMA, **FILE} | arguments
    job = document_adapter(server)[0].extract(arguments.pop("document"), **arguments)
    assert (job.status, job.error.kind) == ("error", "invalid_request")
    assert not server.requests


def test_invalid_parse_format_is_not_sent():
    server = FakeServer()
    job = document_adapter(server)[0].parse(b"x", output_format="markdown", **FILE)
    assert job.error.kind == "invalid_request" and not server.requests


def test_nested_schemas():
    row = {"type": "object", "properties": {"price": {"type": "number"}}}
    schema = {
        "type": "object",
        "properties": {
            "rows": {"type": "array", "items": row}, "kind": {"type": "string", "enum": ["a", "b"]},
            "paid": {"type": "boolean"}, "count": {"type": "integer"},
        },
    }
    assert schema_problem(schema) is None
    valid = {"rows": [{"price": 1.5}, {"price": None}], "kind": "a", "paid": True, "count": 2}
    assert validate_extracted_fields(valid, schema) == []
    problems = validate_extracted_fields({"rows": [{"price": "1"}], "kind": "c", "count": True, "x": 1}, schema)
    assert problems == [
        "x: unexpected field", "rows[0].price: expected number", "kind: not an allowed value", "paid: missing",
        "count: expected integer",
    ]


def score(expected, extracted, kind="text", **options):
    metrics = evaluate_document_extraction({"f": expected}, {"f": extracted}, field_types={"f": kind}, **options)
    json.dumps(metrics, allow_nan=False)
    return metrics["extraction_f1"]


@pytest.mark.parametrize(
    "expected, extracted, kind",
    [
        ("2026-12-28", "28 December 2026", "date"),
        ("2026-12-28", "December 28, 2026", "date"),
        ("2026-12-28", "28/12/2026", "date"),
        ("2026-12-28", "12/28/2026", "date"),
        ("2026-12-28", "२८-१२-२०२६", "date"),
        ("2026-12-28", "2026-12-28T00:00:00Z", "date"),
        ("28 December", "28/12", "date"),
        ("03/04/2026", "03/04/2026", "date"),
        (67095, "₹67,095.00", "amount"),
        ("₹1,50,000", "1.5 lakh rupees", "amount"),
        ("₹500", "Rs. 500", "currency"),
        (1499, 1499.0, "number"),
        (0.1, "0.10", "number"),
        (10**20, "100000000000000000000", "number"),
        ("Suryakiran Traders", "SURYAKIRAN  TRADERS.", "entity"),
        (["Ravi", "Asha"], ["asha", "ravi"], "entity"),
        ("GST-12/A", "gst-12/a", "text"),
        (True, True, "text"),
    ],
)
def test_equivalent_values_match(expected, extracted, kind):
    assert score(expected, extracted, kind) == 1.0


@pytest.mark.parametrize(
    "expected, extracted, kind",
    [
        ("2026-12-28", "2025-12-28", "date"),
        ("2026-12-28", "28 December", "date"),
        ("2026-04-03", "03/04/2026", "date"),
        ("2026-02-30", "30/02/2026", "date"),
        ("₹500", "$500", "amount"),
        ("₹500", "USD 500", "amount"),
        ("₹500", "-₹500", "amount"),
        ("₹500", "₹5000", "amount"),
        ("₹500", "500", "currency"),
        ("₹500", "500 of 600", "amount"),
        (500, "₹500", "number"),
        (15, "15%", "number"),
        ("New Delhi", "Delhi", "entity"),
        ("-5", "5", "text"),
        (True, 1, "text"),
    ],
)
def test_different_values_do_not_match(expected, extracted, kind):
    assert score(expected, extracted, kind) == 0.0


def test_ambiguous_dates_need_an_explicit_order():
    assert score("2026-04-03", "03/04/2026", "date", date_order="DMY") == 1.0
    assert score("2026-03-04", "03/04/2026", "date", date_order="MDY") == 1.0
    assert score("2026-03-04", "03/04/2026", "date", date_order="DMY") == 0.0


@pytest.mark.parametrize(
    "expected, extracted, scores, exact",
    [
        ({"a": "x", "b": "y"}, {"a": "x"}, (1.0, 0.5, 0.6667), False),  # missing
        ({"a": "x", "b": "y"}, {"a": "x", "b": None}, (1.0, 0.5, 0.6667), False),  # null
        ({"a": "x"}, {"a": "x", "b": "y"}, (0.5, 1.0, 0.6667), False),  # extra
        ({"a": "x", "b": None}, {"a": "x", "b": "y"}, (0.5, 1.0, 0.6667), False),  # invented
        ({"a": "x", "b": "y"}, {"a": "x", "b": "z"}, (0.5, 0.5, 0.5), False),  # wrong
        ({"a": "x"}, {"a": "x", "b": None}, (1.0, 1.0, 1.0), True),  # extra null is harmless
        ({"a": "x", "b": None}, {"a": "x", "b": None}, (1.0, 1.0, 1.0), True),
        ({"a": "x", "b": None}, {"a": "x"}, (1.0, 0.5, 0.6667), False),  # null is not missing
        ({"a": "x", "b": ""}, {"a": "x", "b": None}, (1.0, 0.5, 0.6667), False),  # empty is not null
        ({"a": None}, {"a": None}, (1.0, 1.0, 1.0), True),
        ({"a": "x"}, {}, (0.0, 0.0, 0.0), False),
    ],
)
def test_missing_null_and_extra_fields(expected, extracted, scores, exact):
    metrics = evaluate_document_extraction(expected, extracted)
    assert tuple(metrics[f"extraction_{name}"] for name in ("precision", "recall", "f1")) == scores
    assert metrics["extraction_exact_match"] is exact


def test_field_scores_and_accuracies():
    expected = {"date": "2026-12-28", "total": 500, "names": ["Ravi", "Asha"], "items": [{"price": 1}, {"price": 2}]}
    extracted = {
        "date": "28/12/2026", "total": "₹50", "names": ["Ravi"], "items": [{"price": 1}, {"price": 3}]
    }
    metrics = evaluate_document_extraction(
        expected, extracted,
        field_types={"date": "date", "total": "amount", "names": "entity", "items[].price": "amount"},
        required_fields=["date", "items", "gstin"],
    )
    fields = {field["field"]: field for field in metrics["fields"]}
    assert (fields["names"]["precision"], fields["names"]["recall"], fields["names"]["f1"]) == (1.0, 0.5, 0.6667)
    assert fields["items[0].price"]["exact_match"] and not fields["items[1].price"]["exact_match"]
    assert fields["total"]["expected"] == "INR:500" and fields["total"]["extracted"] == "INR:50"
    assert metrics["date_accuracy"] == 1.0
    assert metrics["amount_accuracy"] == 0.3333
    assert metrics["entity_accuracy"] == 0.0
    assert metrics["incomplete_required_fields"] == ["gstin"]
    assert metrics["required_completeness"] == 0.6667


def test_confidence_is_kept_apart_and_never_invented():
    expected = {"a": "x", "b": "y", "rows": [{"c": 1}], "tags": ["p", "q"]}
    annotations = {
        "a": {"confidence": 0.99, "sources": []}, "b": {"sources": []}, "rows": [{"c": {"confidence": 0.5}}],
        "tags": [{"confidence": 0.7}, {}],
    }
    extracted = expected | {"a": "wrong"}
    metrics = evaluate_document_extraction(expected, extracted, annotations=annotations)

    assert metrics["confidence"] == {"a": 0.99, "rows[0].c": 0.5, "tags": [0.7, None]}
    assert {key: value for key, value in metrics.items() if key != "confidence"} == {
        key: value for key, value in evaluate_document_extraction(expected, extracted).items() if key != "confidence"
    }


def test_unknown_field_settings_are_rejected():
    with pytest.raises(ValueError):
        evaluate_document_extraction({}, {}, field_types={"a": "money"})
    with pytest.raises(ValueError):
        evaluate_document_extraction({}, {}, date_order="YMD")


# --- Prism ---


NOUL = {"type": "noul", "instructions": "Is it right?", "criteria": {"true": "right", "false": "wrong"}}
CHOICE = {"type": "choice", "criteria": {"ok": "Fine", "bad": None}}
SCORE = {"type": "score", "instructions": ["Rate it"], "criteria": ["none", "minor", "major"]}
NOUL_ANSWER = {"type": "noul", "noul": 0.9782}
CHOICE_ANSWER = {"type": "choice", "choice": "ok", "confidence": 0.6, "probabilities": {"ok": 0.8, "bad": 0.2}}
SCORE_ANSWER = {
    "type": "score", "score": 0.4, "confidence": 0.7, "probabilities": {"0": 0.7, "1": 0.2, "2": 0.1},
    "legend": {"0": "none", "1": "minor", "2": "major"},
}


def decision(answers):
    return {"model": "sarvam-prism", "answers": answers, "usage": {"input_tokens": 9, "output_tokens": 0}}


def test_all_question_types_and_full_response():
    questions = {"n": NOUL, "c": CHOICE, "s": SCORE}
    response = decision({"n": NOUL_ANSWER, "c": CHOICE_ANSWER, "s": SCORE_ANSWER})
    server = FakeServer(response)

    result = PrismAdapter(client=server.client).decide({"text": "₹5"}, questions)

    assert (server.requests[0].method, server.requests[0].url.path) == ("POST", "/v2/systemone")
    assert server.body() == {"model": "sarvam-prism", "state": {"text": "₹5"}, "questions": questions}
    assert result.error is None
    assert result.answers == response["answers"]
    assert result.raw == response
    assert result.metadata == {"model": "sarvam-prism", "input_tokens": 9}
    assert result.execution_mode == "offline_fixture"


@pytest.mark.parametrize(
    "question",
    [
        None,
        {"type": "rank", "criteria": ["a", "b"]},
        {"type": "noul"},
        {"type": "noul", "criteria": {"maybe": "x"}},
        {"type": "noul", "instructions": "x", "temperature": 0},
        {"type": "choice", "criteria": {"only": "x"}},
        {"type": "choice", "criteria": {str(index): "x" for index in range(256)}},
        {"type": "choice", "criteria": ["a", "b"]},
        {"type": "score", "criteria": ["one"]},
        {"type": "score", "criteria": ["x"] * 11},
        {"type": "score", "criteria": {"0": "a", "1": "b"}},
    ],
)
def test_invalid_questions_are_not_sent(question):
    server = FakeServer()
    assert question_problem(question)
    assert PrismAdapter(client=server.client).decide("x", {"q": question}).error.kind == "invalid_request"
    assert not server.requests


@pytest.mark.parametrize("state, questions", [(None, {"q": NOUL}), ("x", {}), ({"a": float("nan")}, {"q": NOUL})])
def test_invalid_prism_input_is_not_sent(state, questions):
    server = FakeServer()
    assert PrismAdapter(client=server.client).decide(state, questions).error.kind == "invalid_request"
    assert not server.requests


@pytest.mark.parametrize(
    "question, answer",
    [
        (NOUL, {"type": "noul"}),
        (NOUL, {"type": "noul", "noul": 1.2}),
        (NOUL, CHOICE_ANSWER),
        (CHOICE, {key: value for key, value in CHOICE_ANSWER.items() if key != "probabilities"}),
        (CHOICE, CHOICE_ANSWER | {"probabilities": {"ok": 1.0}}),
        (CHOICE, CHOICE_ANSWER | {"probabilities": {"ok": 0.8, "bad": 0.4}}),
        (CHOICE, CHOICE_ANSWER | {"probabilities": {"ok": 1.1, "bad": -0.1}}),
        (CHOICE, CHOICE_ANSWER | {"choice": "bad"}),
        (CHOICE, CHOICE_ANSWER | {"choice": "other"}),
        (SCORE, SCORE_ANSWER | {"probabilities": {"0": 0.7, "1": 0.3}}),
        (SCORE, SCORE_ANSWER | {"score": 5}),
    ],
)
def test_malformed_answers_are_rejected(question, answer):
    result = PrismAdapter(client=FakeServer(decision({"q": answer})).client).decide("x", {"q": question})
    assert (result.answers, result.error.kind) == (None, "invalid_response")


def test_answers_must_cover_every_question():
    result = PrismAdapter(client=FakeServer(decision({"a": NOUL_ANSWER})).client).decide("x", {"a": NOUL, "b": NOUL})
    assert result.error.kind == "invalid_response"
    assert result.raw["answers"] == {"a": NOUL_ANSWER}


@pytest.mark.parametrize("status_code, kind, retryable", ERRORS)
def test_prism_errors(status_code, kind, retryable):
    server = FakeServer(api_error(status_code))
    result = PrismAdapter(client=server.client).decide("x", {"q": NOUL})
    assert (result.error.kind, result.error.retryable, result.answers) == (kind, retryable, None)
    assert len(server.requests) == 1


def test_prism_timeout():
    result = PrismAdapter(client=FakeServer(httpx.ReadTimeout("x")).client).decide("x", {"q": NOUL})
    assert result.error.kind == "timeout"


POLICY = RoutingPolicy(pass_at=0.9, fail_at=0.2)


@pytest.mark.parametrize(
    "probability, expected",
    [
        (1.0, "auto_pass"), (0.9, "auto_pass"), (0.8999, "human_review"), (0.2001, "human_review"), (0.2, "fail"),
        (0.0, "fail"), (None, "human_review"),
    ],
)
def test_routing_boundaries(probability, expected):
    assert route(probability, POLICY) == expected


def test_failed_checks_block_only_auto_pass():
    assert route(0.99, POLICY, [True, False]) == "human_review"
    assert route(0.99, POLICY, [True]) == "auto_pass"
    assert route(0.1, POLICY, [True]) == "fail"


@pytest.mark.parametrize("pass_at, fail_at", [(0.5, 0.5), (0.2, 0.8), (1.1, 0.1), (0.9, -0.1)])
def test_invalid_policies(pass_at, fail_at):
    with pytest.raises(ValueError):
        RoutingPolicy(pass_at, fail_at)


def test_acceptable_probability():
    assert acceptable_probability(EvaluationQuestion(NOUL, frozenset({"yes"})), NOUL_ANSWER) == 0.9782
    assert acceptable_probability(EvaluationQuestion(NOUL, frozenset({"no"})), {"type": "noul", "noul": 0.1}) == 0.9
    assert acceptable_probability(EvaluationQuestion(CHOICE, frozenset({"ok"})), CHOICE_ANSWER) == 0.8
    assert acceptable_probability(EvaluationQuestion(SCORE, frozenset({"0", "1"})), SCORE_ANSWER) == 0.9
    assert acceptable_probability(QUESTIONS["intent_preserved"], None) is None
    assert acceptable_probability(QUESTIONS["intent_preserved"], {"type": "noul"}) is None
    for acceptable in ({"maybe"}, set(), {"yes", "no"}):
        with pytest.raises(ValueError):
            EvaluationQuestion(NOUL, frozenset(acceptable))


def test_routing_is_measured_on_labelled_examples():
    examples = [(0.95, True), (0.92, False), (0.5, True), (0.1, False), (0.15, True)]
    assert evaluate_routing(examples, POLICY) == {
        "examples": 5, "auto_pass": 2, "human_review": 1, "fail": 2, "wrongly_passed": 1, "wrongly_failed": 1,
        "brier_score": 0.3663,
    }
    with pytest.raises(ValueError):
        evaluate_routing([], POLICY)


# --- Workflow ---


def judged(translated_text, *responses):
    translation = translate(FakeServer(TRANSLATED | {"translated_text": translated_text}))
    upstream = evaluate_translation("T1", translation)
    server = FakeServer(*responses)
    question = {"amount_preserved": QUESTIONS["amount_preserved"]}
    return upstream, judge(PrismAdapter(client=server.client), upstream, question, POLICY)[0].record, server


def test_prism_cannot_overrule_deterministic_checks():
    response = decision({"amount_preserved": {"type": "noul", "noul": 0.99}})
    upstream, record, server = judged("₹1,999 दें", response)

    assert upstream.record.metrics["numeric_f1"] == 0.0
    assert "noul" not in json.dumps(upstream.record.metrics)
    assert (record.metrics["prism_route"], record.metrics["route"]) == ("auto_pass", "human_review")
    assert record.metrics["failed_checks"] == ["numeric_exact_match"]
    assert "numeric" not in json.dumps(server.body()["state"])

    assert judged("₹1,499 दें", response)[1].metrics["route"] == "auto_pass"


def test_failed_decision_goes_to_human_review():
    _, record, _ = judged("₹1,499 दें", api_error(503))
    assert record.status == "failed"
    assert (record.metrics["route"], record.metrics["acceptable_probability"]) == ("human_review", None)


def test_failed_upstream_results_are_recorded_but_not_judged():
    upstream = evaluate_translation("T1", translate(FakeServer(api_error(402))))
    assert (upstream.record.status, upstream.record.metrics) == ("failed", {})
    assert upstream.evidence["error"]["kind"] == "insufficient_credits"
    with pytest.raises(ValueError):
        judge(PrismAdapter(client=FakeServer().client), upstream, {}, POLICY)


@pytest.mark.parametrize(
    "prism_mode, upstream_mode, expected",
    [
        ("live", "live", "live"), ("live", "imported", "imported"), ("live", "offline_fixture", "offline_fixture"),
        ("offline_fixture", "live", "offline_fixture"),
    ],
)
def test_a_decision_is_live_only_if_everything_is(prism_mode, upstream_mode, expected):
    stt = STTResult(transcript="₹5", latency_ms=1.0, metadata={}, error=None)
    upstream = evaluate_transcription("S1", "₹5", stt, language="hi-IN", mode=upstream_mode)
    server = FakeServer(decision({"date_preserved": NOUL_ANSWER}))
    prism = PrismAdapter(client=server.client, execution_mode=prism_mode)
    questions = {"date_preserved": QUESTIONS["date_preserved"]}
    assert judge(prism, upstream, questions, POLICY)[0].record.mode == expected


def test_partial_extraction_is_not_auto_passed():
    server = FakeServer(JOB, status("partially_completed"), extract_results({"total": 5}))
    job = document_adapter(server)[0].extract(b"x", schema=SCHEMA, **FILE)
    evaluation = evaluate_extraction("D1", job, {"total": 5}, schema=SCHEMA)
    assert evaluation.record.metrics["extraction_f1"] == 1.0
    assert evaluation.record.metrics["schema_problems"] == ["दिनांक: missing"]
    assert evaluation.checks == {"extraction_exact_match": True, "all_pages_processed": False}


def test_save_run(tmp_path):
    evaluation = evaluate_translation("T1", translate(FakeServer(TRANSLATED)))
    records = save_run(tmp_path, "run-1", [evaluation])

    assert load_records(tmp_path / "run-1.json") == records
    assert records == [replace(evaluation.record, evidence_path="evidence/run-1/001.json")]
    evidence = json.loads((tmp_path / records[0].evidence_path).read_text(encoding="utf-8"))
    assert evidence["translated_text"] == TRANSLATED["translated_text"]
    assert evidence["metadata"]["request_id"] == "req-1"
    assert KEY not in json.dumps(evidence)
    with pytest.raises(FileExistsError):
        save_run(tmp_path, "run-1", [])
    with pytest.raises(ValueError):
        save_run(tmp_path, "../x", [])


def test_fixture_run_is_labelled_and_complete(tmp_path):
    records = run_phase1_fixtures.run(tmp_path)

    assert {record.mode for record in records} == {"offline_fixture"}
    assert {record.product for record in records} == {"mayura", "document_ai", "saaras", "prism"}
    assert {record.metrics["route"] for record in records if record.product == "prism"} == {
        "auto_pass", "human_review", "fail"
    }
    assert load_records(tmp_path / "offline_fixture.json") == records
