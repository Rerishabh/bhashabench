"""Offline tests of the live smoke-test runner. The real SDK runs against an in-memory transport."""

import json
from pathlib import Path
import subprocess
import sys

import httpx
import pytest
from sarvamai import SarvamAI

from app.adapters import sarvam_common
from app.adapters.document_ai_adapter import DocumentAIAdapter
from app.metrics.schema import EvaluationRecord, load_records, save_records
from scripts import smoke_phase1_live as smoke


KEY = "dummy-key"
TRANSLATIONS = {
    "hi-IN": "अपॉइंटमेंट 28 दिसंबर को है। राशि ₹1499 है।",
    "ta-IN": "சந்திப்பு டிசம்பர் 28 அன்று உள்ளது. தொகை ₹1499.",
}
USAGE = {"pages_total": 1, "pages_processed": 1, "pages_succeeded": 1, "pages_failed": 0}


def api_error(status):
    return httpx.Response(status, json={"error": {"message": f"secret {KEY}", "code": "x", "request_id": "req-err"}})


class Server:
    """Answer every Phase 1 endpoint; ``overrides`` replace the answer for a path ending."""

    def __init__(self):
        self.requests = []
        self.overrides = {}
        self.client = SarvamAI(
            api_subscription_key=KEY, httpx_client=httpx.Client(transport=httpx.MockTransport(self.handle))
        )

    def handle(self, request):
        request.read()
        path = request.url.path
        self.requests.append(path)
        for ending, response in self.overrides.items():
            if path.endswith(ending):
                if isinstance(response, BaseException):
                    raise response
                return response if isinstance(response, httpx.Response) else httpx.Response(200, json=response)
        return httpx.Response(200, json=self.answer(path, request))

    def answer(self, path, request):
        if path == "/translate":
            language = json.loads(request.content)["target_language_code"]
            return {
                "request_id": f"req-{language}", "translated_text": TRANSLATIONS[language],
                "source_language_code": "en-IN",
            }
        if path == "/v2/systemone":
            body = json.loads(request.content)
            (name, question), = body["questions"].items()
            answer = {"type": "noul", "noul": 0.97}
            if question["type"] == "score":
                probabilities = {"0": 0.01, "1": 0.01, "2": 0.03, "3": 0.95}
                answer = {
                    "type": "score", "score": 2.92, "confidence": 0.9, "probabilities": probabilities,
                    "legend": dict(zip(probabilities, question["criteria"])),
                }
            return {"model": body["model"], "answers": {name: answer}, "usage": {"input_tokens": 9, "output_tokens": 0}}
        operation = path.rsplit("/", 1)[1]
        if operation in ("parse", "extract"):
            return {"job_id": f"job-{operation}", "status": "pending", "run_id": "run"}
        job_id = path.split("/")[-2]
        if operation == "status":
            return job_status(job_id, "completed")
        common = {"job_id": job_id, "status": "completed", "usage": USAGE}
        if job_id == "job-parse":
            block = {"block_id": "b", "text": "INVOICE", "layout_tag": "section-title", "reading_order": 1}
            pages = [{"page_num": 1, "blocks": [block]}]
            return common | {"type": "digitise", "documents": [{"filename": "x", "page_count": 1, "pages": pages}]}
        annotation = {"confidence": 0.9, "sources": [{"page_num": 1, "filename": "x"}]}
        return common | {
            "type": "extract", "result": smoke.EXPECTED_INVOICE, "version": 1,
            "annotations": dict.fromkeys(smoke.EXPECTED_INVOICE, annotation),
        }


def job_status(job_id, status, **fields):
    return {
        "job_id": job_id, "status": status, "usage": USAGE,
        "created_at": "2026-12-28T00:00:00Z", "updated_at": "2026-12-28T00:00:00Z", **fields,
    }


@pytest.fixture
def server(monkeypatch, tmp_path):
    """Run the production path, with only the SDK transport and the file locations replaced."""
    server = Server()
    monkeypatch.setattr(sarvam_common, "build_client", lambda: server.client)
    monkeypatch.setattr(smoke, "OUTPUT_DIR", tmp_path / "out")
    monkeypatch.setattr(smoke, "ENV_FILE", tmp_path / "dummy-settings.txt")
    monkeypatch.setenv("SARVAM_API_KEY", KEY)
    return server


def read_run(product):
    records = load_records(smoke.OUTPUT_DIR / f"live_smoke_{product}.json")
    evidence = [json.loads((smoke.OUTPUT_DIR / record.evidence_path).read_text(encoding="utf-8")) for record in records]
    return records, evidence


def live(product, *arguments):
    return smoke.main(["--product", product, "--live", *map(str, arguments)])


# --- Dry run and arguments ---


@pytest.mark.parametrize("flags", [[], ["--dry-run"]])
@pytest.mark.parametrize("product", smoke.PRODUCTS)
def test_dry_run_is_the_default_and_has_no_side_effects(server, monkeypatch, capsys, product, flags):
    def forbidden(*_):
        raise AssertionError("a dry run must not load credentials")

    monkeypatch.setattr(smoke, "dotenv_values", forbidden)

    assert smoke.main(["--product", product, *flags]) == 0
    output = capsys.readouterr().out
    assert f"DRY RUN for {product}" in output
    assert all(operation in output for operation in smoke.PLANS[product])
    assert "Input: " in output and f"live_smoke_{product}.json" in output
    assert "No API calls were made" in output
    assert server.requests == []
    assert not smoke.OUTPUT_DIR.exists()


@pytest.mark.parametrize("product", smoke.PRODUCTS)
def test_dry_run_process_opens_no_env_file_or_socket(product):
    code = (
        "import os, runpy, sys\n"
        "def guard(event, args):\n"
        "    if event.startswith('socket.') and event not in ('socket.__new__', 'socket.gethostname'):\n"
        "        os._exit(97)\n"
        "    if event == 'open' and isinstance(args[0], str) and os.path.basename(args[0]) == '.env':\n"
        "        os._exit(98)\n"
        "sys.addaudithook(guard)\n"
        "sys.argv = sys.argv[1:]\n"
        "runpy.run_path(sys.argv[0], run_name='__main__')\n"
    )
    arguments = [sys.executable, "-c", code, smoke.__file__, "--product", product]
    process = subprocess.run(arguments, capture_output=True, encoding="utf-8")

    assert process.returncode == 0, process.stderr
    assert "No API calls were made" in process.stdout


@pytest.mark.parametrize(
    "arguments",
    [
        ["--product", "mayura", "--live", "--dry-run"],
        ["--product", "mayura", "--liv"],
        ["--product", "bulbul"],
        ["--live"],
        ["--product", "mayura", "--evidence", "x.json"],
    ],
)
def test_invalid_arguments_are_rejected(server, arguments):
    with pytest.raises(SystemExit) as error:
        smoke.main(arguments)

    assert error.value.code == 2
    assert server.requests == []


# --- Credentials and output files ---


def test_missing_key_stops_before_any_call(server, monkeypatch, capsys):
    monkeypatch.setenv("SARVAM_API_KEY", " ")

    assert live("mayura") == 2
    assert "SARVAM_API_KEY is not set" in capsys.readouterr().err
    assert server.requests == []
    assert not smoke.OUTPUT_DIR.exists()


def test_live_run_takes_only_the_key_from_the_env_file(server, monkeypatch, capsys):
    monkeypatch.setenv("SARVAM_API_KEY", "")
    monkeypatch.setenv("SMOKE_OTHER", "")
    smoke.ENV_FILE.write_text("SARVAM_API_KEY=file-key\nSMOKE_OTHER=changed\n", encoding="utf-8")

    assert live("mayura") == 0
    assert smoke.os.environ["SARVAM_API_KEY"] == "file-key"
    assert smoke.os.environ["SMOKE_OTHER"] == ""
    assert "file-key" not in "".join(capsys.readouterr())


@pytest.mark.parametrize("product", ["mayura", "document_ai"])
@pytest.mark.parametrize("existing", ["live_smoke_{}.json", "evidence/live_smoke_{}/001.json"])
def test_existing_results_are_not_overwritten(server, capsys, product, existing):
    path = smoke.OUTPUT_DIR / existing.format(product)
    path.parent.mkdir(parents=True)
    path.write_text("keep", encoding="utf-8")

    assert live(product) == 2
    assert "already exist" in capsys.readouterr().err
    assert path.read_text(encoding="utf-8") == "keep"
    assert server.requests == []


def test_offline_fixture_file_is_untouched(server):
    path = smoke.OUTPUT_DIR / "offline_fixture.json"
    path.parent.mkdir(parents=True)
    path.write_text("keep", encoding="utf-8")

    assert live("mayura") == 0
    assert path.read_text(encoding="utf-8") == "keep"


# --- Mayura ---


def test_mayura_saves_both_translations(server, capsys):
    assert live("mayura") == 0

    records, evidence = read_run("mayura")
    assert server.requests == ["/translate", "/translate"]
    assert [(record.language, record.status, record.mode) for record in records] == [
        ("hi-IN", "completed", "live"), ("ta-IN", "completed", "live"),
    ]
    assert all(record.metrics["numeric_f1"] == 1.0 for record in records)
    assert records[0].metrics["numeric_hypothesis_entities"] == {"DATE:12-28": 1, "INR:1499": 1}
    assert [item["translated_text"] for item in evidence] == list(TRANSLATIONS.values())
    assert all(item["source_text"] == smoke.SOURCE_TEXT and item["latency_ms"] >= 0 for item in evidence)
    assert evidence[0]["metadata"]["request_id"] == "req-hi-IN"
    assert KEY not in "".join(capsys.readouterr())


def test_failed_call_with_a_response_is_saved_as_failed(server, capsys):
    server.overrides["/translate"] = api_error(403)

    assert live("mayura") == 1
    records, evidence = read_run("mayura")
    assert [(record.status, record.metrics) for record in records] == [("failed", {})] * 2
    assert evidence[0]["error"]["kind"] == "authentication"
    assert KEY not in "".join(capsys.readouterr()) + json.dumps(evidence)


@pytest.mark.parametrize("error", [httpx.ConnectError("x"), httpx.ReadTimeout("x")])
def test_call_without_a_response_is_not_saved_as_live(server, capsys, error):
    server.overrides["/translate"] = error

    assert live("mayura") == 1
    assert "Sarvam sent no response" in capsys.readouterr().out
    assert not smoke.OUTPUT_DIR.exists()


def test_interrupted_run_keeps_finished_results(server, monkeypatch):
    original = server.answer

    def answer(path, request):
        if len(server.requests) == 2:
            raise KeyboardInterrupt
        return original(path, request)

    monkeypatch.setattr(server, "answer", answer)

    with pytest.raises(KeyboardInterrupt):
        live("mayura")
    assert [record.language for record in read_run("mayura")[0]] == ["hi-IN"]


# --- Document AI ---


def test_document_ai_runs_two_separate_jobs(server):
    assert live("document_ai") == 0

    (parse, extract), (parse_evidence, extract_evidence) = read_run("document_ai")
    assert [path.rsplit("/", 1)[1] for path in server.requests] == [
        "parse", "status", "results", "extract", "status", "results",
    ]
    assert (parse.capability, parse.status, parse.mode, parse.metrics["blocks"]) == ("parse", "completed", "live", 1)
    assert (extract.capability, extract.status, extract.mode) == ("extract", "completed", "live")
    assert extract.metrics["extraction_f1"] == 1.0
    assert extract.metrics["confidence"]["total_amount"] == 0.9
    assert (parse_evidence["job_id"], extract_evidence["job_id"]) == ("job-parse", "job-extract")
    assert extract_evidence["annotations"]["vendor"]["sources"]
    assert set(extract_evidence["raw"]) == {"submission", "status", "results"}


def test_failed_job_is_saved_as_failed_without_fetching_results(server):
    failure = {"code": "BAD_PAGE", "message": "x", "retryable": False}
    server.overrides["job-parse/status"] = job_status("job-parse", "failed", error=failure)

    assert live("document_ai") == 1
    (parse, extract), evidence = read_run("document_ai")
    assert (parse.status, parse.metrics, evidence[0]["failure_code"]) == ("failed", {}, "BAD_PAGE")
    assert extract.status == "completed"
    assert not any(path.endswith("job-parse/results") for path in server.requests)


def test_unfinished_job_is_saved_as_timeout(server, monkeypatch):
    monkeypatch.setattr(smoke, "DocumentAIAdapter", lambda: DocumentAIAdapter(poll_timeout_s=0))
    server.overrides["job-extract/status"] = job_status("job-extract", "running")

    assert live("document_ai") == 1
    records, evidence = read_run("document_ai")
    assert [record.status for record in records] == ["completed", "timeout"]
    assert (records[1].metrics, evidence[1]["job_id"]) == ({}, "job-extract")


def test_lost_connection_after_submission_keeps_the_job_id(server):
    server.overrides["job-extract/status"] = httpx.ConnectError("x")

    assert live("document_ai") == 1
    records, evidence = read_run("document_ai")
    assert (records[1].status, evidence[1]["job_id"]) == ("error", "job-extract")


# --- Prism ---


@pytest.fixture
def evidence_file(server):
    assert live("mayura") == 0
    server.requests.clear()
    return smoke.OUTPUT_DIR / "live_smoke_mayura.json"


def rewrite(path, **changes):
    save_records(path, [EvaluationRecord.from_dict(record.to_dict() | changes) for record in load_records(path)])


def test_prism_judges_the_saved_output_in_two_calls(server, evidence_file):
    assert live("prism", "--evidence", evidence_file) == 0

    records, evidence = read_run("prism")
    assert server.requests == ["/v2/systemone"] * 2
    assert [record.metrics["question_type"] for record in records] == ["noul", "score"]
    assert all((record.mode, record.metrics["route"]) == ("live", "auto_pass") for record in records)
    assert all(record.metrics["thresholds_calibrated"] is False for record in records)
    assert records[1].metrics["answer"]["probabilities"] == {"0": 0.01, "1": 0.01, "2": 0.03, "3": 0.95}
    assert evidence[0]["state"] == {"source_text": smoke.SOURCE_TEXT, "translated_text": TRANSLATIONS["hi-IN"]}
    assert evidence[0]["upstream"]["deterministic_checks"] == {"numeric_exact_match": True}
    assert not any(name.startswith("numeric_") for name in records[0].metrics)


def test_prism_accepts_an_extraction(server):
    assert live("document_ai") == 0
    assert live("prism", "--evidence", smoke.OUTPUT_DIR / "live_smoke_document_ai.json") == 0

    records, evidence = read_run("prism")
    assert records[0].metrics["upstream_product"] == "document_ai"
    assert evidence[0]["state"] == {"expected": smoke.EXPECTED_INVOICE, "result": smoke.EXPECTED_INVOICE}


def test_failed_deterministic_check_blocks_auto_pass(server, monkeypatch):
    monkeypatch.setitem(TRANSLATIONS, "hi-IN", "अपॉइंटमेंट 28 नवंबर को है। राशि ₹1499 है।")
    assert live("mayura") == 0
    assert live("prism", "--evidence", smoke.OUTPUT_DIR / "live_smoke_mayura.json") == 0

    for record in read_run("prism")[0]:
        assert (record.metrics["prism_route"], record.metrics["route"]) == ("auto_pass", "human_review")
        assert record.metrics["failed_checks"] == ["numeric_exact_match"]


def test_failed_prism_call_goes_to_human_review(server, evidence_file):
    server.overrides["/systemone"] = api_error(503)

    assert live("prism", "--evidence", evidence_file) == 1
    assert [(record.status, record.metrics["route"]) for record in read_run("prism")[0]] == [
        ("failed", "human_review")
    ] * 2


def test_prism_uses_the_first_successful_result(server, evidence_file):
    first, second = load_records(evidence_file)
    save_records(evidence_file, [EvaluationRecord.from_dict(first.to_dict() | {"status": "failed"}), second])

    assert live("prism", "--evidence", evidence_file) == 0
    assert read_run("prism")[0][0].input_id == "smoke-ta-IN"


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"mode": "offline_fixture"}, "only live records"),
        ({"mode": "imported"}, "only live records"),
        ({"status": "failed"}, "failed or is incomplete"),
        ({"product": "saaras", "capability": "transcribe"}, "no Mayura translation"),
        ({"evidence_path": None}, "missing or unreadable"),
        ({"evidence_path": "evidence/none.json"}, "missing or unreadable"),
        ({"evidence_path": "../outside.json"}, "missing or unreadable"),
        ({"metrics": {}}, "no numeric_exact_match"),
    ],
)
def test_unusable_records_are_rejected_as_evidence(server, evidence_file, capsys, changes, message):
    (smoke.OUTPUT_DIR.parent / "outside.json").write_text("{}", encoding="utf-8")
    rewrite(evidence_file, **changes)

    assert live("prism", "--evidence", evidence_file) == 2
    assert message in capsys.readouterr().err
    assert server.requests == []


@pytest.mark.parametrize(
    "changes", [{"translated_text": None}, {"translated_text": " "}, {"source_text": "hello"}, {"error": {"kind": "x"}}]
)
def test_evidence_without_usable_output_is_rejected(server, evidence_file, changes):
    path = smoke.OUTPUT_DIR / load_records(evidence_file)[0].evidence_path
    path.write_text(json.dumps(json.loads(path.read_text(encoding="utf-8")) | changes), encoding="utf-8")

    assert live("prism", "--evidence", evidence_file) == 2
    assert server.requests == []


@pytest.mark.parametrize("content", [None, "{not json", "[]", "{}", '[{"mode": "live"}]'])
def test_missing_or_malformed_evidence_file_is_rejected(server, tmp_path, content):
    path = tmp_path / "evidence.json"
    if content is not None:
        path.write_text(content, encoding="utf-8")

    assert live("prism", "--evidence", path) == 2
    assert server.requests == []


def test_prism_needs_evidence_and_rejects_the_fixture_run(server, tmp_path, capsys):
    from scripts import run_phase1_fixtures

    run_phase1_fixtures.run(tmp_path / "fixtures")

    assert live("prism") == 2
    assert "needs --evidence" in capsys.readouterr().err
    assert live("prism", "--evidence", tmp_path / "fixtures" / "offline_fixture.json") == 2
    assert "not offline_fixture" in capsys.readouterr().err
    assert server.requests == []


def test_invoice_fixture_is_a_local_png():
    assert smoke.INVOICE_FILE.read_bytes().startswith(b"\x89PNG")
    assert Path(smoke.INVOICE_FILE).is_relative_to(smoke.ROOT / "datasets")
