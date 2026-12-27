"""Compare Bulbul v3, Bulbul v4-flash and the preview TTS model on a fixed prompt set.

Run from ``backend/``::

    python scripts/benchmark_tts_3way.py --dry-run
    python scripts/benchmark_tts_3way.py [--with-stt]
    python scripts/benchmark_tts_3way.py --with-stt --repeats 5 --output-dir ../outputs/tts_benchmark_3way_r5

A run makes 18 TTS calls per repeat, plus up to as many STT calls with ``--with-stt``.

Configuration comes from the process environment, filled in from ``backend/.env``
unless ``--no-env-file`` is passed: SARVAM_API_KEY, SARVAM_BETA_TTS_MODEL,
SARVAM_BETA_TTS_URL (optional) and SARVAM_BETA_TTS_SPEAKER (or ``--beta-speaker``).

Outputs go to ``outputs/tts_benchmark_3way/`` unless ``--output-dir`` is passed (relative paths start
at the current directory). A run overwrites the results already in its output directory.
"""

import argparse
import csv
import json
import logging
import math
import os
import statistics
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from dotenv import load_dotenv

from app.adapters.sarvam_beta_tts import MAX_TEXT_LENGTH, SarvamBetaTTSAdapter
from app.adapters.sarvam_stt import SarvamSTTAdapter
from app.adapters.sarvam_tts import SarvamTTSAdapter
from app.metrics.evaluator import calculate_cer, calculate_wer


OUTPUT_DIR = BACKEND_DIR.parent / "outputs" / "tts_benchmark_3way"
BETA_LABEL = "sarvam-latest-tts"
MODEL_LABELS = ("bulbul:v3", "bulbul:v4-flash", BETA_LABEL)
SAMPLE_RATE = 22050
# Code-mixed references keep English words in Latin script, which is what "codemix" returns.
STT_MODES = {"hindi": "transcribe", "code_mixed": "codemix"}


@dataclass(frozen=True)
class Prompt:
    id: str
    category: str
    topic: str
    text: str
    language: str = "hi-IN"


PROMPTS = (
    Prompt("hi_greeting", "hindi", "greeting", "नमस्ते, आपका स्वागत है। आज आप कैसे हैं?"),
    Prompt("hi_numbers", "hindi", "numbers_dates", "आपकी अगली बैठक 15 जनवरी 2027 को सुबह 10 बजे होगी।"),
    Prompt("hi_conversation", "hindi", "conversation", "कल शाम को बारिश हो रही थी, इसलिए हम घर पर ही रहे और चाय पी।"),
    Prompt("mix_greeting", "code_mixed", "greeting", "Hello दोस्तों, हमारे new platform पर आपका welcome है।"),
    Prompt("mix_numbers", "code_mixed", "numbers_dates", "आपका order 25 December को deliver होगा और total amount 1499 रुपये है।"),
    Prompt("mix_conversation", "code_mixed", "conversation", "यार, आज office में meeting बहुत लंबी थी, तो मैं lunch भी नहीं कर पाया।"),
)

RUN_FIELDS = (
    "model", "prompt_id", "repeat_index", "category", "topic", "speaker", "success", "latency_ms", "audio_bytes",
    "audio_file", "error_kind", "status_code", "stt_mode", "stt_latency_ms", "stt_error_kind", "reference_text",
    "transcript", "cer", "wer",
)
AGGREGATE_FIELDS = (
    "model", "runs", "successes", "success_rate", "median_latency_ms", "mean_latency_ms", "mean_audio_bytes",
    "stt_scored", "mean_cer", "mean_wer",
)
SUMMARY_FIELDS = (
    "model", "prompt_id", "count", "success_count", "failure_count", "min_latency_ms", "median_latency_ms",
    "mean_latency_ms", "p95_latency_ms", "max_latency_ms", "mean_cer", "mean_wer",
)


def quiet_http_logging() -> None:
    """httpx logs request URLs at INFO level, which would expose a private endpoint."""
    for name in ("httpx", "httpcore"):
        logging.getLogger(name).setLevel(logging.WARNING)


def validate_prompts(prompts: tuple[Prompt, ...] = PROMPTS) -> list[str]:
    problems = []
    if len({prompt.id for prompt in prompts}) != len(prompts):
        problems.append("Prompt ids must be unique.")
    for prompt in prompts:
        if not prompt.text.strip() or len(prompt.text) >= MAX_TEXT_LENGTH:
            problems.append(f"Prompt {prompt.id} must be non-empty and under {MAX_TEXT_LENGTH} characters.")
        if prompt.category not in STT_MODES:
            problems.append(f"Prompt {prompt.id} has an unknown category.")
    return problems


def validate_config(beta_speaker: str) -> list[str]:
    """Name each missing setting without ever including a configured value."""
    problems = [
        f"{name} is not set."
        for name in ("SARVAM_API_KEY", "SARVAM_BETA_TTS_MODEL")
        if not os.environ.get(name, "").strip()
    ]
    if not beta_speaker:
        problems.append("Set SARVAM_BETA_TTS_SPEAKER or pass --beta-speaker.")
    return problems


def sensitive_values() -> list[str]:
    url = os.environ.get("SARVAM_BETA_TTS_URL", "").strip()
    values = [os.environ.get(name, "").strip() for name in ("SARVAM_API_KEY", "SARVAM_BETA_TTS_MODEL")]
    values += [url, urlsplit(url).netloc]
    return sorted((value for value in values if value), key=len, reverse=True)


def redact(text: str | None, sensitive: list[str]) -> str | None:
    if text is None:
        return None
    for value in sensitive:
        start = text.casefold().find(value.casefold())
        while start != -1:
            text = f"{text[:start]}[redacted]{text[start + len(value):]}"
            start = text.casefold().find(value.casefold())
    return text


def build_tts_adapters(beta_speaker: str) -> dict:
    return {
        "bulbul:v3": SarvamTTSAdapter(model="bulbul:v3", speech_sample_rate=SAMPLE_RATE),
        "bulbul:v4-flash": SarvamTTSAdapter(model="bulbul:v4-flash", speech_sample_rate=SAMPLE_RATE),
        BETA_LABEL: SarvamBetaTTSAdapter(
            speaker=beta_speaker, speech_sample_rate=SAMPLE_RATE, public_model_alias=BETA_LABEL
        ),
    }


def build_stt_adapters() -> dict:
    return {category: SarvamSTTAdapter(mode=mode) for category, mode in STT_MODES.items()}


def run_one(label, adapter, prompt, stt_adapters, output_dir, sensitive, repeat_index=1, repeats=1) -> dict:
    result = adapter.synthesize(prompt.text, language=prompt.language)
    success = result.error is None and bool(result.audio)
    row = dict.fromkeys(RUN_FIELDS)
    row.update(
        model=label,
        prompt_id=prompt.id,
        repeat_index=repeat_index,
        reference_text=prompt.text,
        category=prompt.category,
        topic=prompt.topic,
        speaker=redact(result.metadata.get("speaker"), sensitive),
        success=success,
        latency_ms=round(result.latency_ms, 1),
        audio_bytes=len(result.audio) if success else 0,
        error_kind=result.error.kind if result.error else None,
        status_code=result.error.status_code if result.error else None,
    )

    suffix = f"_r{repeat_index}" if repeats > 1 else ""
    audio_file = Path("audio") / f"{label.replace(':', '-')}_{prompt.id}{suffix}.wav"
    # A clip left by an earlier run must not look like the result of a failed call.
    (output_dir / audio_file).unlink(missing_ok=True)
    if not success:
        return row
    (output_dir / audio_file).write_bytes(result.audio)
    row["audio_file"] = audio_file.as_posix()

    if stt_adapters is not None:
        transcription = stt_adapters[prompt.category].transcribe(
            result.audio, filename=audio_file.name, content_type="audio/wav", language=prompt.language
        )
        row["stt_mode"] = STT_MODES[prompt.category]
        row["stt_latency_ms"] = round(transcription.latency_ms, 1)
        # A failed transcription is left unscored rather than treated as empty text.
        if transcription.error:
            row["stt_error_kind"] = transcription.error.kind
        else:
            row["transcript"] = redact(transcription.transcript, sensitive)
            row["cer"] = round(calculate_cer(prompt.text, transcription.transcript), 4)
            row["wer"] = round(calculate_wer(prompt.text, transcription.transcript), 4)
    return row


def planned_calls(repeats: int, models=MODEL_LABELS, prompts=PROMPTS) -> int:
    return len(models) * len(prompts) * repeats


def run_benchmark(tts_adapters, stt_adapters, output_dir, sensitive, prompts=PROMPTS, repeats=1) -> list[dict]:
    (output_dir / "audio").mkdir(parents=True, exist_ok=True)
    labels = list(tts_adapters)
    total = planned_calls(repeats, labels, prompts)
    rows = []
    # Whole sweeps are repeated, so samples of one pair are spread over the run.
    for repeat_index in range(1, repeats + 1):
        for index, prompt in enumerate(prompts):
            # Rotate the order so that no model always runs first for a prompt.
            shift = (index + repeat_index - 1) % len(labels)
            for label in labels[shift:] + labels[:shift]:
                print(f"[{len(rows) + 1}/{total}] {label} {prompt.id} #{repeat_index}", flush=True)
                rows.append(run_one(
                    label, tts_adapters[label], prompt, stt_adapters, output_dir, sensitive, repeat_index, repeats
                ))
    return rows


def _summarize(function, values: list, digits: int) -> float | None:
    return round(function(values), digits) if values else None


def aggregate(rows: list[dict], labels=MODEL_LABELS) -> list[dict]:
    """Summarize per model; latency and size cover successful syntheses only."""
    summaries = []
    for label in labels:
        runs = [row for row in rows if row["model"] == label]
        successes = [row for row in runs if row["success"]]
        scored = [row for row in successes if row["cer"] is not None]
        latencies = [row["latency_ms"] for row in successes]
        summaries.append({
            "model": label,
            "runs": len(runs),
            "successes": len(successes),
            "success_rate": round(len(successes) / len(runs), 4) if runs else None,
            "median_latency_ms": _summarize(statistics.median, latencies, 1),
            "mean_latency_ms": _summarize(statistics.mean, latencies, 1),
            "mean_audio_bytes": _summarize(statistics.mean, [row["audio_bytes"] for row in successes], 1),
            "stt_scored": len(scored),
            "mean_cer": _summarize(statistics.mean, [row["cer"] for row in scored], 4),
            "mean_wer": _summarize(statistics.mean, [row["wer"] for row in scored], 4),
        })
    return summaries


def percentile(values: list[float], fraction: float) -> float:
    """Linear interpolation between the closest ranks of the ascending samples.

    With ``position = (n - 1) * fraction``, ``lower = floor(position)`` and
    ``upper = min(lower + 1, n - 1)``, the result is
    ``x[lower] + (position - lower) * (x[upper] - x[lower])``.
    p95 uses ``fraction = 0.95``; a single sample is returned unchanged.
    """
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (position - lower) * (ordered[upper] - ordered[lower])


def latency_stats(latencies: list[float]) -> dict:
    functions = {
        "min": min,
        "median": statistics.median,
        "mean": statistics.mean,
        "p95": lambda values: percentile(values, 0.95),
        "max": max,
    }
    return {f"{name}_latency_ms": _summarize(function, latencies, 1) for name, function in functions.items()}


def group_stats(runs: list[dict]) -> dict:
    """Latency covers successful syntheses; CER/WER cover successful transcriptions."""
    successes = [row for row in runs if row["success"]]
    scored = [row for row in successes if row["cer"] is not None]
    return {
        "count": len(runs),
        "success_count": len(successes),
        "failure_count": len(runs) - len(successes),
        **latency_stats([row["latency_ms"] for row in successes]),
        "mean_cer": _summarize(statistics.mean, [row["cer"] for row in scored], 4),
        "mean_wer": _summarize(statistics.mean, [row["wer"] for row in scored], 4),
    }


def summarize(rows: list[dict]) -> dict:
    by_model, by_model_prompt = {}, {}
    for row in rows:
        by_model.setdefault(row["model"], []).append(row)
        by_model_prompt.setdefault((row["model"], row["prompt_id"]), []).append(row)
    return {
        "by_model": [
            {"model": model, **group_stats(by_model[model])} for model in MODEL_LABELS if model in by_model
        ],
        "by_model_prompt": [
            {"model": model, "prompt_id": prompt_id, **group_stats(runs)}
            for (model, prompt_id), runs in sorted(
                by_model_prompt.items(), key=lambda item: MODEL_LABELS.index(item[0][0])
            )
        ],
    }


def write_results(
    rows: list[dict], summaries: list[dict], output_dir: Path, with_stt: bool, repeats: int = 1
) -> None:
    summary = summarize(rows)
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "with_stt": with_stt,
        "repeats": repeats,
        "audio_format": "wav",
        "sample_rate_hz": SAMPLE_RATE,
        "prompts": [vars(prompt) for prompt in PROMPTS],
        "runs": rows,
        "aggregates": summaries,
        "summary": summary,
    }
    (output_dir / "results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    fields = ["row_type", *dict.fromkeys(RUN_FIELDS + AGGREGATE_FIELDS + SUMMARY_FIELDS)]
    model_stats = {entry["model"]: entry for entry in summary["by_model"]}
    # The BOM lets Excel display Devanagari transcripts correctly.
    with (output_dir / "summary.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({"row_type": "run", **row} for row in rows)
        writer.writerows(
            {"row_type": "aggregate", **entry, **model_stats.get(entry["model"], {})} for entry in summaries
        )
        writer.writerows({"row_type": "prompt_aggregate", **entry} for entry in summary["by_model_prompt"])


def format_table(summaries: list[dict]) -> str:
    headers = ("model", "success", "median ms", "mean ms", "mean bytes", "STT n", "mean CER", "mean WER")
    table = [headers]
    for summary in summaries:
        values = (
            summary["model"],
            f"{summary['successes']}/{summary['runs']}",
            summary["median_latency_ms"],
            summary["mean_latency_ms"],
            summary["mean_audio_bytes"],
            summary["stt_scored"],
            summary["mean_cer"],
            summary["mean_wer"],
        )
        table.append(tuple("-" if value is None else str(value) for value in values))
    widths = [max(len(line[column]) for line in table) for column in range(len(headers))]
    return "\n".join("  ".join(cell.ljust(width) for cell, width in zip(line, widths)) for line in table)


def positive_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError:
        number = 0
    if number < 1:
        raise argparse.ArgumentTypeError(f"must be an integer >= 1, got {value!r}")
    return number


def resolve_output_dir(value: str | None) -> Path:
    return Path(value).expanduser().resolve() if value else OUTPUT_DIR


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark three Sarvam TTS models.")
    parser.add_argument("--dry-run", action="store_true", help="validate config and prompts without API calls")
    parser.add_argument("--with-stt", action="store_true", help="transcribe each clip and compute CER/WER")
    parser.add_argument("--beta-speaker", help="preview model voice (default: SARVAM_BETA_TTS_SPEAKER)")
    parser.add_argument("--no-env-file", action="store_true", help="do not load backend/.env")
    parser.add_argument("--repeats", type=positive_int, default=1, help="runs per model and prompt (default: 1)")
    parser.add_argument("--output-dir", help=f"where to write results (default: {OUTPUT_DIR})")
    args = parser.parse_args(argv)
    output_dir = resolve_output_dir(args.output_dir)

    quiet_http_logging()
    if not args.no_env_file:
        load_dotenv(BACKEND_DIR / ".env")
    beta_speaker = (args.beta_speaker or os.environ.get("SARVAM_BETA_TTS_SPEAKER") or "").strip()

    problems = validate_prompts() + validate_config(beta_speaker)
    if args.dry_run:
        for prompt in PROMPTS:
            print(f"{prompt.id:<18}{prompt.category:<12}{prompt.language}  {len(prompt.text)} chars")
        tts_calls = planned_calls(args.repeats)
        stt_calls = tts_calls if args.with_stt else 0
        print(f"Models: {', '.join(MODEL_LABELS)}")
        print(f"Planned calls: {tts_calls} TTS, up to {stt_calls} STT")
        existing = " (existing results will be overwritten)" if (output_dir / "results.json").exists() else ""
        print(f"Output directory: {output_dir}{existing}")
        endpoint = "custom" if os.environ.get("SARVAM_BETA_TTS_URL", "").strip() else "adapter default (public)"
        print(f"{BETA_LABEL} endpoint: {endpoint}")
    for problem in problems:
        print(f"Problem: {problem}")
    if problems:
        return 1
    if args.dry_run:
        print("Dry run OK. No API calls were made.")
        return 0

    try:
        tts_adapters = build_tts_adapters(beta_speaker)
        stt_adapters = build_stt_adapters() if args.with_stt else None
        try:
            rows = run_benchmark(
                tts_adapters, stt_adapters, output_dir, sensitive_values(), repeats=args.repeats
            )
        finally:
            tts_adapters[BETA_LABEL].close()
        summaries = aggregate(rows)
        write_results(rows, summaries, output_dir, args.with_stt, args.repeats)
    except Exception as exception:
        # Only the type is shown: messages and tracebacks may contain private values.
        print(f"Benchmark failed: {type(exception).__name__}")
        return 1

    print(f"\n{format_table(summaries)}\n\nResults written to {output_dir}")
    return 0 if all(row["success"] for row in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
