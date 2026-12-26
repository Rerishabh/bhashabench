import csv
import json
import logging

import pytest

from app.adapters.base import ProviderError, STTResult, TTSResult
from scripts import benchmark_tts_3way as benchmark


KEY = "dummy-key"
MODEL = "dummy-beta-model"
URL = "https://beta.example.invalid/dummy-tts"


@pytest.fixture(autouse=True)
def environment(monkeypatch, tmp_path):
    monkeypatch.setenv("SARVAM_API_KEY", KEY)
    monkeypatch.setenv("SARVAM_BETA_TTS_MODEL", MODEL)
    monkeypatch.setenv("SARVAM_BETA_TTS_URL", URL)
    monkeypatch.setenv("SARVAM_BETA_TTS_SPEAKER", "dummy_speaker")
    monkeypatch.setattr(benchmark, "OUTPUT_DIR", tmp_path / "out")

    def forbid_load_dotenv(*args, **kwargs):
        raise AssertionError("tests must not read .env")

    monkeypatch.setattr(benchmark, "load_dotenv", forbid_load_dotenv)


class FakeTTS:
    def __init__(self, latencies=(), error=None):
        self.latencies = list(latencies)
        self.error = error
        self.closed = False

    def synthesize(self, text, *, language, voice=None):
        latency = self.latencies.pop(0) if self.latencies else 10.0
        audio = None if self.error else b"RIFFfake"
        return TTSResult(audio, "wav", 22050, latency, {"speaker": "dummy_speaker"}, self.error)

    def close(self):
        self.closed = True


class FakeSTT:
    def __init__(self, transcript=None, error=None):
        self.transcript = transcript
        self.error = error

    def transcribe(self, audio, **kwargs):
        return STTResult(self.transcript, 5.0, {}, self.error)


def fake_adapters(**overrides):
    return {label: overrides.get(label, FakeTTS()) for label in benchmark.MODEL_LABELS}


def test_prompt_set_matches_the_design():
    assert benchmark.validate_prompts() == []
    assert [prompt.category for prompt in benchmark.PROMPTS] == ["hindi"] * 3 + ["code_mixed"] * 3
    assert {prompt.language for prompt in benchmark.PROMPTS} == {"hi-IN"}
    assert all(len(prompt.text) < 500 for prompt in benchmark.PROMPTS)


def test_dry_run_builds_no_adapters_and_prints_no_private_values(monkeypatch, capsys):
    def forbid(*args, **kwargs):
        raise AssertionError("dry run must not build adapters")

    monkeypatch.setattr(benchmark, "build_tts_adapters", forbid)
    monkeypatch.setattr(benchmark, "build_stt_adapters", forbid)

    assert benchmark.main(["--dry-run", "--with-stt", "--no-env-file"]) == 0

    output = capsys.readouterr().out
    assert "18 TTS, up to 18 STT" in output
    for value in (KEY, MODEL, URL, "beta.example.invalid"):
        assert value not in output
    assert not benchmark.OUTPUT_DIR.exists()
    assert logging.getLogger("httpx").level == logging.WARNING


@pytest.mark.parametrize("name", ["SARVAM_API_KEY", "SARVAM_BETA_TTS_MODEL", "SARVAM_BETA_TTS_SPEAKER"])
@pytest.mark.parametrize("flags", [["--dry-run"], []])
def test_missing_config_stops_before_any_call(monkeypatch, capsys, name, flags):
    monkeypatch.delenv(name)
    monkeypatch.setattr(benchmark, "build_tts_adapters", lambda speaker: pytest.fail("must not run"))

    assert benchmark.main([*flags, "--no-env-file"]) == 1
    assert name in capsys.readouterr().out


def test_full_run_writes_audio_results_and_aggregates(monkeypatch, capsys):
    adapters = fake_adapters(**{"bulbul:v3": FakeTTS([10, 20, 30, 40, 50, 120])})
    reference = benchmark.PROMPTS[0].text
    monkeypatch.setattr(benchmark, "build_tts_adapters", lambda speaker: adapters)
    monkeypatch.setattr(
        benchmark, "build_stt_adapters", lambda: {name: FakeSTT(reference) for name in benchmark.STT_MODES}
    )

    assert benchmark.main(["--with-stt", "--no-env-file"]) == 0

    output_dir = benchmark.OUTPUT_DIR
    report = json.loads((output_dir / "results.json").read_text(encoding="utf-8"))
    assert len(report["runs"]) == 18
    assert len(list((output_dir / "audio").glob("*.wav"))) == 18
    v3 = report["aggregates"][0]
    assert (v3["median_latency_ms"], v3["mean_latency_ms"], v3["success_rate"]) == (35.0, 45.0, 1.0)
    assert (v3["mean_audio_bytes"], v3["stt_scored"]) == (8.0, 6)
    first = next(row for row in report["runs"] if row["prompt_id"] == "hi_greeting")
    assert (first["cer"], first["wer"]) == (0.0, 0.0)
    with (output_dir / "summary.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["row_type"] for row in rows] == ["run"] * 18 + ["aggregate"] * 3
    assert adapters[benchmark.BETA_LABEL].closed
    assert "sarvam-latest-tts" in capsys.readouterr().out


def test_failures_are_not_scored_and_stale_audio_is_removed(tmp_path):
    error = ProviderError("rate_limit", 429, "Sarvam rate limit exceeded.", True)
    adapters = fake_adapters(**{"bulbul:v3": FakeTTS(error=error)})
    stale = tmp_path / "audio" / "bulbul-v3_hi_greeting.wav"
    stale.parent.mkdir()
    stale.write_bytes(b"old")
    stt = {name: FakeSTT(error=error) for name in benchmark.STT_MODES}

    rows = benchmark.run_benchmark(adapters, stt, tmp_path, [])
    v3, v4, _ = benchmark.aggregate(rows)

    assert not stale.exists()
    assert (v3["success_rate"], v3["median_latency_ms"], v3["mean_cer"]) == (0.0, None, None)
    assert (v4["success_rate"], v4["stt_scored"], v4["mean_wer"]) == (1.0, 0, None)


def test_private_values_are_redacted_from_outputs(tmp_path):
    stt = {name: FakeSTT(f"{KEY} {MODEL.upper()} {URL} beta.example.invalid") for name in benchmark.STT_MODES}

    rows = benchmark.run_benchmark(fake_adapters(), stt, tmp_path, benchmark.sensitive_values())
    benchmark.write_results(rows, benchmark.aggregate(rows), tmp_path, with_stt=True)

    for name in ("results.json", "summary.csv"):
        written = (tmp_path / name).read_text(encoding="utf-8-sig").casefold()
        for value in (KEY, MODEL, URL, "beta.example.invalid"):
            assert value not in written


def test_unexpected_errors_show_only_the_type(monkeypatch, capsys):
    def explode(speaker):
        raise RuntimeError(f"{KEY} {MODEL} {URL}")

    monkeypatch.setattr(benchmark, "build_tts_adapters", explode)

    assert benchmark.main(["--no-env-file"]) == 1
    assert capsys.readouterr().out.strip() == "Benchmark failed: RuntimeError"


def test_real_adapters_are_configured_without_calls():
    adapters = benchmark.build_tts_adapters("dummy_speaker")

    assert tuple(adapters) == benchmark.MODEL_LABELS
    assert adapters["bulbul:v4-flash"].model == "bulbul:v4-flash"
    assert adapters[benchmark.BETA_LABEL].public_model_alias == "sarvam-latest-tts"
    adapters[benchmark.BETA_LABEL].close()
