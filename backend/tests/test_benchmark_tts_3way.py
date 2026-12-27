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
    assert [row["row_type"] for row in rows] == ["run"] * 18 + ["aggregate"] * 3 + ["prompt_aggregate"] * 18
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


@pytest.mark.parametrize("value", ["0", "-1", "1.5", "abc"])
def test_invalid_repeats_are_rejected(monkeypatch, capsys, value):
    monkeypatch.setattr(benchmark, "build_tts_adapters", lambda speaker: pytest.fail("must not run"))

    with pytest.raises(SystemExit) as error:
        benchmark.main(["--repeats", value, "--no-env-file"])

    assert error.value.code == 2
    assert "must be an integer >= 1" in capsys.readouterr().err


@pytest.mark.parametrize(
    "flags, planned",
    [
        ([], "18 TTS, up to 0 STT"),
        (["--repeats", "5"], "90 TTS, up to 0 STT"),
        (["--repeats", "5", "--with-stt"], "90 TTS, up to 90 STT"),
    ],
)
def test_dry_run_shows_planned_calls(capsys, flags, planned):
    assert benchmark.main(["--dry-run", "--no-env-file", *flags]) == 0
    assert planned in capsys.readouterr().out


def test_output_dir_resolution(monkeypatch, tmp_path):
    working_dir = tmp_path / "backend"
    working_dir.mkdir()
    monkeypatch.chdir(working_dir)
    expected = (tmp_path / "outputs" / "sweep").resolve()

    assert benchmark.resolve_output_dir(None) == benchmark.OUTPUT_DIR
    assert benchmark.resolve_output_dir("../outputs/sweep") == expected
    assert benchmark.resolve_output_dir(str(expected)) == expected


def test_repeated_run_writes_only_to_the_chosen_directory(monkeypatch, tmp_path):
    adapters = fake_adapters(**{"bulbul:v3": FakeTTS(range(10, 310, 10))})
    reference = benchmark.PROMPTS[0].text
    monkeypatch.setattr(benchmark, "build_tts_adapters", lambda speaker: adapters)
    monkeypatch.setattr(
        benchmark, "build_stt_adapters", lambda: {name: FakeSTT(reference) for name in benchmark.STT_MODES}
    )
    target = tmp_path / "sweep"

    flags = ["--with-stt", "--no-env-file", "--repeats", "5", "--output-dir", str(target)]
    assert benchmark.main(flags) == 0

    assert not benchmark.OUTPUT_DIR.exists()
    assert len(list((target / "audio").glob("*.wav"))) == 90
    report = json.loads((target / "results.json").read_text(encoding="utf-8"))
    assert (report["repeats"], len(report["runs"])) == (5, 90)
    texts = {prompt.id: prompt.text for prompt in benchmark.PROMPTS}
    assert all(row["reference_text"] == texts[row["prompt_id"]] for row in report["runs"])
    pairs = {}
    for row in report["runs"]:
        pairs.setdefault((row["model"], row["prompt_id"]), []).append(row["repeat_index"])
    assert len(pairs) == 18
    assert all(indices == [1, 2, 3, 4, 5] for indices in pairs.values())

    by_model = report["summary"]["by_model"]
    assert [entry["model"] for entry in by_model] == list(benchmark.MODEL_LABELS)
    assert [by_model[0][name] for name in ("count", "success_count", "failure_count")] == [30, 30, 0]
    assert len(report["summary"]["by_model_prompt"]) == 18
    assert {entry["count"] for entry in report["summary"]["by_model_prompt"]} == {5}
    with (target / "summary.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert (rows[0]["repeat_index"], rows[0]["reference_text"]) == ("1", reference)
    v3 = next(row for row in rows if row["row_type"] == "aggregate")
    assert (v3["count"], v3["min_latency_ms"], v3["p95_latency_ms"], v3["max_latency_ms"]) == (
        "30", "10", "285.5", "300"
    )
    assert sum(row["row_type"] == "prompt_aggregate" for row in rows) == 18


@pytest.mark.parametrize(
    "latencies, expected",
    [
        ([42.0], (42.0, 42.0, 42.0, 42.0, 42.0)),
        # p95 position is (5 - 1) * 0.95 = 3.8, so 40 + 0.8 * (120 - 40) = 104.
        ([120.0, 10.0, 40.0, 20.0, 30.0], (10.0, 30.0, 44.0, 104.0, 120.0)),
    ],
)
def test_latency_stats(latencies, expected):
    stats = benchmark.latency_stats(latencies)

    names = ("min", "median", "mean", "p95", "max")
    assert tuple(stats[f"{name}_latency_ms"] for name in names) == expected


def test_group_stats_separate_failures_from_scores():
    runs = [
        {"success": True, "latency_ms": 10.0, "cer": 0.1, "wer": 0.2},
        {"success": True, "latency_ms": 30.0, "cer": None, "wer": None},
        {"success": False, "latency_ms": 999.0, "cer": None, "wer": None},
    ]

    stats = benchmark.group_stats(runs)

    assert (stats["count"], stats["success_count"], stats["failure_count"]) == (3, 2, 1)
    assert (stats["max_latency_ms"], stats["mean_cer"], stats["mean_wer"]) == (30.0, 0.1, 0.2)
    assert benchmark.group_stats(runs[2:])["p95_latency_ms"] is None


def test_real_adapters_are_configured_without_calls():
    adapters = benchmark.build_tts_adapters("dummy_speaker")

    assert tuple(adapters) == benchmark.MODEL_LABELS
    assert adapters["bulbul:v4-flash"].model == "bulbul:v4-flash"
    assert adapters[benchmark.BETA_LABEL].public_model_alias == "sarvam-latest-tts"
    adapters[benchmark.BETA_LABEL].close()
