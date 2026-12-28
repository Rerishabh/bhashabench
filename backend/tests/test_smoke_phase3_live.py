"""Offline tests of the Phase 3 smoke-test runner. The real SDK runs against an in-memory server."""

import functools
import json
import subprocess
import sys

import httpx
import pytest

from app.metrics.schema import load_records
from scripts import smoke_phase3_live as smoke
from test_voice_agents_adapter import CLOSE, ENV, HEARD, KEY, PRIVATE, REPLY, STANDARD_KEY, Server, audio_chunk, text, transcript


@pytest.fixture
def server(monkeypatch, tmp_path):
    """Run the production path, with only the transport, waiting times and file locations replaced."""
    server = Server(monkeypatch)
    timeouts = {
        "connect_timeout_s": 0.3,
        "greeting_timeout_s": 0.05,
        "response_timeout_s": 0.4,
        "settle_s": 0.05,
        "call_leading_silence_s": 0.0,
        "trailing_silence_s": 0.0,
    }
    monkeypatch.setattr(smoke, "VoiceAgentsAdapter", functools.partial(smoke.VoiceAgentsAdapter, **timeouts))
    monkeypatch.setattr(smoke, "OUTPUT_DIR", tmp_path / "out")
    monkeypatch.setattr(smoke, "ENV_FILE", tmp_path / "dummy-settings.txt")
    monkeypatch.delenv(smoke.VERSION_VARIABLE, raising=False)
    monkeypatch.delenv(smoke.INTERACTION_TYPE_VARIABLE, raising=False)
    for name, value in (ENV | {"SARVAM_API_KEY": STANDARD_KEY}).items():
        monkeypatch.setenv(name, value)
    return server


def live():
    return smoke.main(["--product", "voice_agents", "--live"])


def read_run():
    (record,) = load_records(smoke.OUTPUT_DIR / "live_smoke_voice_agents.json")
    return record, json.loads((smoke.OUTPUT_DIR / record.evidence_path).read_text(encoding="utf-8"))


# --- Dry run and arguments ---


@pytest.mark.parametrize("flags", [[], ["--dry-run"]])
def test_dry_run_is_the_default_and_has_no_side_effects(server, monkeypatch, capsys, flags):
    def forbidden(*_, **__):
        raise AssertionError("a dry run must not load .env or create a session")

    monkeypatch.setattr(smoke, "dotenv_values", forbidden)
    monkeypatch.setattr(smoke, "VoiceAgentsAdapter", forbidden)

    assert smoke.main(["--product", "voice_agents", *flags]) == 0
    output = capsys.readouterr().out
    assert "DRY RUN for voice_agents" in output and "No API calls were made" in output
    assert "All settings have a valid form" in output
    assert not any(value in output for value in PRIVATE)
    assert server.requests == []
    assert not smoke.OUTPUT_DIR.exists()


def test_dry_run_reports_missing_settings(server, monkeypatch, capsys):
    monkeypatch.delenv("SARVAM_VOICE_AGENT_APP_ID")
    assert smoke.main(["--product", "voice_agents"]) == 0
    assert "Not ready: SARVAM_VOICE_AGENT_APP_ID is not set" in capsys.readouterr().out


def test_dry_run_reflects_call_interaction_type(server, monkeypatch, capsys):
    monkeypatch.setenv(smoke.INTERACTION_TYPE_VARIABLE, "call")
    assert smoke.main(["--product", "voice_agents", "--dry-run"]) == 0
    output = capsys.readouterr().out
    assert "1 call session streaming PCM audio chunks" in output
    assert "resampled from 22050 Hz to 16000 Hz" in output
    assert "SARVAM_VOICE_AGENT_INTERACTION_TYPE: set (optional)" in output


def test_dry_run_process_opens_no_env_file_or_socket():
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
    arguments = [sys.executable, "-c", code, smoke.__file__, "--product", "voice_agents"]
    process = subprocess.run(arguments, capture_output=True, encoding="utf-8")

    assert process.returncode == 0, process.stderr
    assert "No API calls were made" in process.stdout


@pytest.mark.parametrize(
    "arguments",
    [
        ["--product", "voice_agents", "--live", "--dry-run"],
        ["--product", "voice_agents", "--liv"],
        ["--product", "dictate"],
        ["--live"],
    ],
)
def test_invalid_arguments_are_rejected(server, arguments):
    with pytest.raises(SystemExit) as error:
        smoke.main(arguments)
    assert error.value.code == 2
    assert server.requests == []


# --- Settings and output files ---


def test_missing_settings_stop_before_any_call(server, monkeypatch, capsys):
    monkeypatch.setenv("SARVAM_VOICE_AGENT_ORG_ID", "")
    assert live() == 2
    assert "SARVAM_VOICE_AGENT_ORG_ID is not set" in capsys.readouterr().err
    assert server.requests == []
    assert not smoke.OUTPUT_DIR.exists()


def test_env_file_fills_only_unset_settings(server, monkeypatch, capsys):
    monkeypatch.setenv("SARVAM_VOICE_AGENT_APP_ID", "")
    monkeypatch.delenv("SMOKE_OTHER", raising=False)
    lines = ["SARVAM_VOICE_AGENT_API_KEY=file-key", "SARVAM_VOICE_AGENT_APP_ID=file-app", "SMOKE_OTHER=changed"]
    smoke.ENV_FILE.write_text("\n".join(lines), encoding="utf-8")

    assert live() == 0
    (request,) = server.requests
    assert "/apps/file-app/" in request.url.path
    assert request.headers["X-API-Key"] == KEY
    assert "SMOKE_OTHER" not in smoke.os.environ
    assert smoke.os.environ["SARVAM_VOICE_AGENT_API_KEY"] == KEY
    output = "".join(capsys.readouterr())
    assert "SARVAM_VOICE_AGENT_API_KEY was read from the environment" in output
    assert "file-app" not in output and "file-key" not in output


def test_voice_agents_key_is_read_from_the_env_file(server, monkeypatch, capsys):
    monkeypatch.delenv("SARVAM_VOICE_AGENT_API_KEY")
    smoke.ENV_FILE.write_text("SARVAM_API_KEY=other\nSARVAM_VOICE_AGENT_API_KEY=file-key", encoding="utf-8")

    assert live() == 0
    assert server.requests[0].headers["X-API-Key"] == "file-key"
    assert "SARVAM_VOICE_AGENT_API_KEY" not in smoke.os.environ
    assert smoke.os.environ["SARVAM_API_KEY"] == STANDARD_KEY
    output = "".join(capsys.readouterr())
    assert "was read from backend/.env" in output and "file-key" not in output


def test_standard_key_alone_does_not_start_a_session(server, monkeypatch, capsys):
    monkeypatch.delenv("SARVAM_VOICE_AGENT_API_KEY")
    smoke.ENV_FILE.write_text("SARVAM_API_KEY=file-key", encoding="utf-8")
    assert live() == 2
    assert "SARVAM_VOICE_AGENT_API_KEY is not set" in capsys.readouterr().err
    assert server.requests == []


@pytest.mark.parametrize("existing", ["live_smoke_voice_agents.json", "evidence/live_smoke_voice_agents/001.json"])
def test_existing_results_are_not_overwritten(server, capsys, existing):
    path = smoke.OUTPUT_DIR / existing
    path.parent.mkdir(parents=True)
    path.write_text("keep", encoding="utf-8")

    assert live() == 2
    error = capsys.readouterr().err
    assert "already exist" in error and "move" in error
    assert path.read_text(encoding="utf-8") == "keep"
    assert server.requests == []


@pytest.mark.parametrize("content", [None, b"not audio"])
def test_unusable_audio_stops_before_any_call(server, monkeypatch, tmp_path, capsys, content):
    path = tmp_path / "audio.wav"
    if content is not None:
        path.write_bytes(content)
    monkeypatch.setattr(smoke, "AUDIO_FILE", path)
    assert live() == 2
    assert "audio fixture" in capsys.readouterr().err
    assert server.requests == []


# --- Live path ---


def test_completed_session_is_saved_and_scored(server, capsys):
    assert live() == 0

    record, evidence = read_run()
    assert len(server.requests) == 1
    assert (record.product, record.status, record.mode) == ("voice_agents", "completed", "live")
    assert record.metrics["numeric_f1"] == 1.0
    assert (evidence["user_transcript"], evidence["agent_transcript"]) == (HEARD, REPLY)
    assert evidence["metadata"]["audio"]["source_sample_rate"] == 22050
    output = "".join(capsys.readouterr()) + json.dumps(evidence)
    assert "all expected values kept" in output
    assert not any(value in output for value in PRIVATE)


def test_completed_call_session_is_saved_and_scored(server, monkeypatch, capsys):
    monkeypatch.setenv(smoke.INTERACTION_TYPE_VARIABLE, "call")
    server.on_audio_chunk = [transcript("user", HEARD), audio_chunk(), transcript("bot", REPLY)]

    assert live() == 0

    (request,) = server.requests
    assert dict(request.url.params) == {"interaction_type": "call"}
    record, evidence = read_run()
    assert (record.product, record.status, record.mode) == ("voice_agents", "completed", "live")
    assert evidence["metadata"]["interaction_type"] == "call"
    assert evidence["metadata"]["audio"]["sample_rate"] == 16000
    assert record.metrics["numeric_f1"] == 1.0
    output = "".join(capsys.readouterr()) + json.dumps(evidence)
    assert not any(value in output for value in PRIVATE)


def test_lost_values_are_reported_but_are_not_an_execution_failure(server, capsys):
    server.on_note = [text(HEARD), text("ठीक है।")]
    assert live() == 0
    assert "EXPECTED VALUES MISSING" in capsys.readouterr().out
    assert read_run()[0].metrics["numeric_f1"] == 0.0


def test_unscored_session_returns_nonzero(server):
    server.on_note = [text("नमस्ते"), text(HEARD)]
    assert live() == 1
    assert read_run()[0].metrics["not_scored"]


@pytest.mark.parametrize("reply", [[], [text(HEARD), CLOSE]])
def test_failed_session_is_saved_as_failed(server, reply):
    server.on_note = reply
    assert live() == 1
    record, _ = read_run()
    assert (record.status, record.mode) == ("failed", "live")
    assert "numeric_f1" not in record.metrics


def test_rejected_credentials_are_saved_as_failed(server, capsys):
    server.url_response = httpx.Response(401, json={"code": "UNAUTHORIZED", "message": KEY})
    assert live() == 1
    record, evidence = read_run()
    assert record.metrics["error_kind"] == "authentication"
    output = capsys.readouterr().out
    for line in ("HTTP status: 401", "error code: UNAUTHORIZED", "failed step: signed_url", "Settings > API Key"):
        assert line in output
    assert not any(value in output + json.dumps(evidence) for value in PRIVATE)


@pytest.mark.parametrize("error", [httpx.ConnectError("x"), httpx.ReadTimeout("x")])
def test_session_without_a_response_is_not_saved(server, capsys, error):
    server.url_response = error
    assert live() == 1
    assert "Sarvam sent no response" in capsys.readouterr().out
    assert not smoke.OUTPUT_DIR.exists()
