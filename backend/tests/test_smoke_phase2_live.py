"""Offline tests of the Phase 2 smoke-test runner. The real SDK runs against an in-memory transport."""

import json
import subprocess
import sys
import wave

import httpx
import pytest
from sarvamai import SarvamAI

from app.adapters import sarvam_common
from app.metrics.schema import load_records
from scripts import smoke_phase2_live as smoke


KEY = "dummy-key"
ANSWER = "मेरा ऑर्डर 28 दिसंबर को वितरित होगा और कुल राशि ₹1,499 है।"
CHAT, LIST, DICTATE = "/v2/chat/completions", "/v2/models", "/v2/dictate"


def api_error(status):
    return httpx.Response(status, json={"error": {"message": f"secret {KEY}", "code": "x", "request_id": "req-err"}})


class Server:
    """Answer every Phase 2 endpoint; ``overrides`` replace the answer for a path."""

    def __init__(self):
        self.requests = []
        self.models = list(smoke.MODELS)
        self.overrides = {}
        self.client = SarvamAI(
            api_subscription_key=KEY, httpx_client=httpx.Client(transport=httpx.MockTransport(self.handle))
        )

    def handle(self, request):
        request.read()
        path = request.url.path
        self.requests.append(path)
        response = self.overrides.get(path)
        if isinstance(response, BaseException):
            raise response
        return response or httpx.Response(200, json=self.answer(path, request))

    def answer(self, path, request):
        if path == LIST:
            return {"data": [{"id": name, "created": 1, "owned_by": "x"} for name in self.models]}
        if path == CHAT:
            model = json.loads(request.content)["model"]
            message = {"role": "assistant", "content": ANSWER}
            return {
                "id": f"cmpl-{model}", "created": 1, "model": model,
                "choices": [{"index": 0, "finish_reason": "stop", "message": message}],
                "usage": {"prompt_tokens": 9, "completion_tokens": 9, "total_tokens": 18},
            }
        return {
            "request_id": "req-d", "model": "dictate-snapshot", "transcript": smoke.AUDIO_REFERENCE,
            "text": smoke.AUDIO_REFERENCE, "corrections": [], "usage": {"audio_duration_s": 4.693, "words": 12},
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


def live(product):
    return smoke.main(["--product", product, "--live"])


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
        ["--product", "dictate", "--live", "--dry-run"],
        ["--product", "dictate", "--liv"],
        ["--product", "mayura"],
        ["--live"],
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

    assert live("token_factory") == 2
    assert "SARVAM_API_KEY is not set" in capsys.readouterr().err
    assert server.requests == []
    assert not smoke.OUTPUT_DIR.exists()


def test_live_run_takes_only_the_key_from_the_env_file(server, monkeypatch, capsys):
    monkeypatch.setenv("SARVAM_API_KEY", "")
    monkeypatch.setenv("SMOKE_OTHER", "")
    smoke.ENV_FILE.write_text("SARVAM_API_KEY=file-key\nSMOKE_OTHER=changed\n", encoding="utf-8")

    assert live("dictate") == 0
    assert smoke.os.environ["SARVAM_API_KEY"] == "file-key"
    assert smoke.os.environ["SMOKE_OTHER"] == ""
    assert "file-key" not in "".join(capsys.readouterr())


@pytest.mark.parametrize("product", smoke.PRODUCTS)
@pytest.mark.parametrize("existing", ["live_smoke_{}.json", "evidence/live_smoke_{}/001.json"])
def test_existing_results_are_not_overwritten(server, capsys, product, existing):
    path = smoke.OUTPUT_DIR / existing.format(product)
    path.parent.mkdir(parents=True)
    path.write_text("keep", encoding="utf-8")

    assert live(product) == 2
    assert "already exist" in capsys.readouterr().err
    assert path.read_text(encoding="utf-8") == "keep"
    assert server.requests == []


# --- Live path ---


def test_token_factory_saves_one_record_per_model(server, capsys):
    assert live("token_factory") == 0

    records, evidence = read_run("token_factory")
    assert server.requests == [LIST, CHAT, CHAT]
    assert [record.metrics["model"] for record in records] == list(smoke.MODELS)
    assert all((record.status, record.mode) == ("completed", "live") for record in records)
    assert all(record.metrics["numeric_f1"] == 1.0 for record in records)
    assert records[0].metrics["numeric_reference_entities"] == {"DATE:12-28": 1, "INR:1499": 1}
    assert [item["text"] for item in evidence] == [ANSWER, ANSWER]
    assert KEY not in "".join(capsys.readouterr())


def test_unlisted_model_is_skipped_and_not_saved(server, capsys):
    server.models = [smoke.MODELS[1]]

    assert live("token_factory") == 1
    assert server.requests == [LIST, CHAT]
    assert [record.metrics["model"] for record in read_run("token_factory")[0]] == [smoke.MODELS[1]]
    assert "model_unavailable" in capsys.readouterr().out


def test_failed_listing_does_not_stop_the_models(server):
    server.overrides[LIST] = api_error(503)

    assert live("token_factory") == 1
    assert [record.status for record in read_run("token_factory")[0]] == ["completed", "completed"]


def test_dictate_saves_the_transcription(server, capsys):
    assert live("dictate") == 0

    (record,), (evidence,) = read_run("dictate")
    assert server.requests == [DICTATE]
    assert (record.status, record.mode, record.language) == ("completed", "live", "hi-IN")
    assert (record.metrics["wer"], record.metrics["cer"], record.metrics["numeric_f1"]) == (0.0, 0.0, 1.0)
    assert evidence["reference"] == smoke.AUDIO_REFERENCE
    assert evidence["metadata"]["mode"] == "codemix"
    assert KEY not in "".join(capsys.readouterr())


@pytest.mark.parametrize("product, path, count", [("token_factory", CHAT, 2), ("dictate", DICTATE, 1)])
def test_failed_call_with_a_response_is_saved_as_failed(server, capsys, product, path, count):
    server.overrides[path] = api_error(403)

    assert live(product) == 1
    records, evidence = read_run(product)
    assert [(record.status, record.metrics["error_kind"]) for record in records] == [("failed", "authentication")] * count
    assert KEY not in "".join(capsys.readouterr()) + json.dumps(evidence)


@pytest.mark.parametrize("product", smoke.PRODUCTS)
@pytest.mark.parametrize("error", [httpx.ConnectError("x"), httpx.ReadTimeout("x")])
def test_calls_without_a_response_are_not_saved(server, capsys, product, error):
    server.overrides = dict.fromkeys((LIST, CHAT, DICTATE), error)

    assert live(product) == 1
    assert "Sarvam sent no response" in capsys.readouterr().out
    assert not smoke.OUTPUT_DIR.exists()


def test_interrupted_run_keeps_finished_results(server, monkeypatch):
    original = server.answer

    def answer(path, request):
        if len(server.requests) == 3:
            raise KeyboardInterrupt
        return original(path, request)

    monkeypatch.setattr(server, "answer", answer)

    with pytest.raises(KeyboardInterrupt):
        live("token_factory")
    assert [record.metrics["model"] for record in read_run("token_factory")[0]] == [smoke.MODELS[0]]


def test_audio_fixture_is_a_short_local_wav():
    assert smoke.AUDIO_FILE.is_relative_to(smoke.ROOT / "datasets")
    with wave.open(str(smoke.AUDIO_FILE)) as audio:
        assert 0 < audio.getnframes() / audio.getframerate() <= 30
