"""Export sanitized static evidence and curated WAV audio for the BhashaBench frontend."""

import json
from pathlib import Path
import re
import shutil
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
OUTPUTS = ROOT / "outputs"
FRONTEND_PUBLIC = ROOT / "frontend" / "public"
DATA_DIR = FRONTEND_PUBLIC / "data"
AUDIO_DIR = FRONTEND_PUBLIC / "audio"

MAX_AUDIO_BYTES = 20 * 1024 * 1024
PRIVATE_KEYS = ("api_key", "token", "signed_url", "authorization", "endpoint_url", "secret")


def sanitize_value(value: Any) -> Any:
    if isinstance(value, dict):
        cleaned = {}
        for k, v in value.items():
            if any(pk in k.lower() for pk in PRIVATE_KEYS):
                continue
            cleaned[k] = sanitize_value(v)
        return cleaned
    if isinstance(value, list):
        return [sanitize_value(item) for item in value]
    if isinstance(value, str):
        # Strip any accidental Windows/POSIX user paths or signed query tokens
        value = re.sub(r"[A-Za-z]:\\Users\\[^\s\"']+", "[local-path]", value)
        value = re.sub(r"https?://[^\s\"']*\?(?:[^\"'\s]*token=[^\"'\s]*)", "[redacted-url]", value)
        value = re.sub(r"wss?://[^\s\"']+", "[redacted-ws-url]", value)
        return value
    return value


def write_json(name: str, payload: Any) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = DATA_DIR / name
    path.write_text(json.dumps(sanitize_value(payload), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def export_audio() -> tuple[int, int]:
    if AUDIO_DIR.exists():
        shutil.rmtree(AUDIO_DIR)
    (AUDIO_DIR / "shootout").mkdir(parents=True, exist_ok=True)
    (AUDIO_DIR / "pilot").mkdir(parents=True, exist_ok=True)
    (AUDIO_DIR / "voice_agents").mkdir(parents=True, exist_ok=True)

    count = 0
    total_bytes = 0

    for wav in sorted((OUTPUTS / "tts_benchmark_3way_r5" / "audio").glob("*_r1.wav")):
        dest = AUDIO_DIR / "shootout" / wav.name
        shutil.copy2(wav, dest)
        count += 1
        total_bytes += dest.stat().st_size

    for wav in sorted((OUTPUTS / "multilingual_9lang_v3_v4_pilot" / "audio").glob("*.wav")):
        dest = AUDIO_DIR / "pilot" / wav.name
        shutil.copy2(wav, dest)
        count += 1
        total_bytes += dest.stat().st_size

    va_src = ROOT / "datasets" / "synthetic_dictate_hi_en.wav"
    va_dest = AUDIO_DIR / "voice_agents" / va_src.name
    shutil.copy2(va_src, va_dest)
    count += 1
    total_bytes += va_dest.stat().st_size

    assert total_bytes <= MAX_AUDIO_BYTES, f"Audio budget exceeded: {total_bytes} > {MAX_AUDIO_BYTES}"
    return count, total_bytes


def export_shootout() -> dict[str, Any]:
    raw = json.loads((OUTPUTS / "tts_benchmark_3way_r5" / "results.json").read_text(encoding="utf-8"))
    runs = []
    for run in raw.get("runs", []):
        item = dict(run)
        audio_file = item.get("audio_file")
        if audio_file and item.get("repeat_index") == 1:
            wav_name = Path(audio_file).name
            if (AUDIO_DIR / "shootout" / wav_name).exists():
                item["audio_url"] = f"/audio/shootout/{wav_name}"
        item.pop("audio_file", None)
        runs.append(item)
    payload = {
        "generated_at": raw.get("generated_at"),
        "repeats": raw.get("repeats"),
        "sample_rate_hz": raw.get("sample_rate_hz"),
        "audio_format": raw.get("audio_format"),
        "with_stt": raw.get("with_stt"),
        "prompts": raw.get("prompts", []),
        "aggregates": raw.get("aggregates", []),
        "summary": raw.get("summary", {}),
        "runs": runs,
    }
    write_json("tts_shootout.json", payload)
    return payload


def export_pilot() -> list[dict[str, Any]]:
    pilot = json.loads((OUTPUTS / "multilingual_9lang_v3_v4_pilot" / "results.json").read_text(encoding="utf-8"))
    numeric = json.loads((OUTPUTS / "numeric_preservation_day5" / "evaluation.json").read_text(encoding="utf-8"))
    num_index = {(r["id"], r["model"]): r for r in numeric.get("records", [])}

    merged = []
    for row in pilot:
        item = dict(row)
        audio_file = item.pop("audio_file", None)
        if audio_file:
            wav_name = Path(audio_file).name
            if (AUDIO_DIR / "pilot" / wav_name).exists():
                item["audio_url"] = f"/audio/pilot/{wav_name}"
        num = num_index.get((item.get("id"), item.get("model")), {})
        item["numeric"] = {
            "precision": num.get("precision"),
            "recall": num.get("recall"),
            "f1": num.get("f1"),
            "exact_match": num.get("exact_match"),
            "reference_entities": num.get("reference_entities", {}),
            "hypothesis_entities": num.get("hypothesis_entities", {}),
        }
        merged.append(item)
    write_json("multilingual_pilot.json", merged)
    return merged


def export_voice_agents() -> dict[str, Any]:
    records = json.loads((OUTPUTS / "phase3_integrations" / "live_smoke_voice_agents.json").read_text(encoding="utf-8"))
    record = records[0]
    ev_path = OUTPUTS / "phase3_integrations" / record["evidence_path"]
    evidence = json.loads(ev_path.read_text(encoding="utf-8"))
    payload = {
        "record": record,
        "evidence": evidence,
        "audio_url": "/audio/voice_agents/synthetic_dictate_hi_en.wav",
    }
    write_json("voice_agents_call.json", payload)
    return payload


def export_integrations() -> list[dict[str, Any]]:
    all_records = []
    for phase, folder in [
        ("phase1", OUTPUTS / "phase1_integrations"),
        ("phase2", OUTPUTS / "phase2_integrations"),
        ("phase3", OUTPUTS / "phase3_integrations"),
    ]:
        for json_file in sorted(folder.glob("*.json")):
            records = json.loads(json_file.read_text(encoding="utf-8"))
            for rec in records:
                entry = {"phase": phase, "source_file": json_file.name, **rec}
                ev_rel = rec.get("evidence_path")
                if ev_rel:
                    ev_file = (folder / ev_rel).resolve()
                    if ev_file.is_relative_to(folder.resolve()) and ev_file.exists():
                        entry["evidence"] = json.loads(ev_file.read_text(encoding="utf-8"))
                entry.pop("evidence_path", None)
                all_records.append(entry)
    write_json("integrations.json", all_records)
    return all_records


def main() -> None:
    audio_count, audio_bytes = export_audio()
    shootout = export_shootout()
    pilot = export_pilot()
    export_voice_agents()
    integrations = export_integrations()

    live_count = sum(1 for r in integrations if r.get("mode") == "live")
    offline_count = sum(1 for r in integrations if r.get("mode") == "offline_fixture")
    imported_count = sum(1 for r in integrations if r.get("mode") == "imported")
    products = sorted({r["product"] for r in integrations} | {"bulbul:v3", "bulbul:v4-flash", "sarvam-latest-tts"})

    summary = {
        "supported_languages_count": 10,
        "reported_offline_tests": 1219,
        "products_with_evidence": products,
        "products_with_evidence_count": len(products),
        "live_record_count": live_count,
        "offline_fixture_count": offline_count,
        "imported_count": imported_count,
        "tts_shootout_runs": len(shootout.get("runs", [])),
        "multilingual_pilot_records": len(pilot),
        "exported_wav_count": audio_count,
        "exported_audio_bytes": audio_bytes,
    }
    write_json("summary.json", summary)
    print(f"Exported {audio_count} WAVs ({audio_bytes / (1024 * 1024):.2f} MB) and {len(integrations)} integration records.")


if __name__ == "__main__":
    main()
