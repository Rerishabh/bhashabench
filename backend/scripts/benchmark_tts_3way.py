"""Compare Bulbul v3, Bulbul v4-flash and the preview TTS model on a fixed prompt set.

Run from ``backend/``::

    python scripts/benchmark_tts_3way.py --dry-run
    python scripts/benchmark_tts_3way.py [--with-stt]

A run makes 18 TTS calls, plus up to 18 STT calls with ``--with-stt``.

Configuration comes from the process environment, filled in from ``backend/.env``
unless ``--no-env-file`` is passed: SARVAM_API_KEY, SARVAM_BETA_TTS_MODEL,
SARVAM_BETA_TTS_URL (optional) and SARVAM_BETA_TTS_SPEAKER (or ``--beta-speaker``).

Outputs go to ``outputs/tts_benchmark_3way/`` and are overwritten by each run.
"""

import argparse
import csv
import json
import logging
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
    "model", "prompt_id", "category", "topic", "speaker", "success", "latency_ms", "audio_bytes", "audio_file",
    "error_kind", "status_code", "stt_mode", "stt_latency_ms", "stt_error_kind", "transcript", "cer", "wer",
)
AGGREGATE_FIELDS = (
    "model", "runs", "successes", "success_rate", "median_latency_ms", "mean_latency_ms", "mean_audio_bytes",
    "stt_scored", "mean_cer", "mean_wer",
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


def run_one(label, adapter, prompt, stt_adapters, output_dir, sensitive) -> dict:
    result = adapter.synthesize(prompt.text, language=prompt.language)
    success = result.error is None and bool(result.audio)
    row = dict.fromkeys(RUN_FIELDS)
    row.update(
        model=label,
        prompt_id=prompt.id,
        category=prompt.category,
        topic=prompt.topic,
        speaker=redact(result.metadata.get("speaker"), sensitive),
        success=success,
        latency_ms=round(result.latency_ms, 1),
        audio_bytes=len(result.audio) if success else 0,
        error_kind=result.error.kind if result.error else None,
        status_code=result.error.status_code if result.error else None,
    )

    audio_file = Path("audio") / f"{label.replace(':', '-')}_{prompt.id}.wav"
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


def run_benchmark(tts_adapters, stt_adapters, output_dir, sensitive, prompts=PROMPTS) -> list[dict]:
    (output_dir / "audio").mkdir(parents=True, exist_ok=True)
    labels = list(tts_adapters)
    rows = []
    for index, prompt in enumerate(prompts):
        # Rotate the order so that no model always runs first for a prompt.
        shift = index % len(labels)
        for label in labels[shift:] + labels[:shift]:
            print(f"[{len(rows) + 1}/{len(prompts) * len(labels)}] {label} {prompt.id}", flush=True)
            rows.append(run_one(label, tts_adapters[label], prompt, stt_adapters, output_dir, sensitive))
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


def write_results(rows: list[dict], summaries: list[dict], output_dir: Path, with_stt: bool) -> None:
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "with_stt": with_stt,
        "audio_format": "wav",
        "sample_rate_hz": SAMPLE_RATE,
        "prompts": [vars(prompt) for prompt in PROMPTS],
        "runs": rows,
        "aggregates": summaries,
    }
    (output_dir / "results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    fields = ["row_type", *dict.fromkeys(RUN_FIELDS + AGGREGATE_FIELDS)]
    # The BOM lets Excel display Devanagari transcripts correctly.
    with (output_dir / "summary.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({"row_type": "run", **row} for row in rows)
        writer.writerows({"row_type": "aggregate", **summary} for summary in summaries)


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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark three Sarvam TTS models.")
    parser.add_argument("--dry-run", action="store_true", help="validate config and prompts without API calls")
    parser.add_argument("--with-stt", action="store_true", help="transcribe each clip and compute CER/WER")
    parser.add_argument("--beta-speaker", help="preview model voice (default: SARVAM_BETA_TTS_SPEAKER)")
    parser.add_argument("--no-env-file", action="store_true", help="do not load backend/.env")
    args = parser.parse_args(argv)

    quiet_http_logging()
    if not args.no_env_file:
        load_dotenv(BACKEND_DIR / ".env")
    beta_speaker = (args.beta_speaker or os.environ.get("SARVAM_BETA_TTS_SPEAKER") or "").strip()

    problems = validate_prompts() + validate_config(beta_speaker)
    if args.dry_run:
        for prompt in PROMPTS:
            print(f"{prompt.id:<18}{prompt.category:<12}{prompt.language}  {len(prompt.text)} chars")
        stt_calls = len(PROMPTS) * len(MODEL_LABELS) if args.with_stt else 0
        print(f"Models: {', '.join(MODEL_LABELS)}")
        print(f"Planned calls: {len(PROMPTS) * len(MODEL_LABELS)} TTS, up to {stt_calls} STT")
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
            rows = run_benchmark(tts_adapters, stt_adapters, OUTPUT_DIR, sensitive_values())
        finally:
            tts_adapters[BETA_LABEL].close()
        summaries = aggregate(rows)
        write_results(rows, summaries, OUTPUT_DIR, args.with_stt)
    except Exception as exception:
        # Only the type is shown: messages and tracebacks may contain private values.
        print(f"Benchmark failed: {type(exception).__name__}")
        return 1

    print(f"\n{format_table(summaries)}\n\nResults written to {OUTPUT_DIR}")
    return 0 if all(row["success"] for row in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
