import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

from backend.app.adapters.sarvam_stt import SarvamSTTAdapter
from backend.app.adapters.sarvam_tts import MAX_TEXT_LENGTH, SarvamTTSAdapter
from backend.app.metrics.evaluator import evaluate_pair

DATASET_DEFAULT = ROOT / "datasets" / "multilingual_9lang_pilot.jsonl"
ENV_DEFAULT = ROOT / "backend" / ".env"
OUT_DEFAULT = ROOT / "outputs" / "multilingual_9lang_pilot"

MODELS = ("bulbul:v3", "bulbul:v4-flash")
EXPECTED_LANGUAGES = (
    "bn-IN",
    "ta-IN",
    "te-IN",
    "mr-IN",
    "gu-IN",
    "kn-IN",
    "ml-IN",
    "pa-IN",
    "od-IN",
)
# Capability-specific REST STT code (Odia uses od-IN on REST/Batch, or-IN only on Realtime)
REST_STT_CODES = {lang: lang for lang in EXPECTED_LANGUAGES}

# Explicit (model, language) -> {"speaker": str | None, "speaker_verified": bool}
# Populate with verified voices from Sarvam's speaker catalog before live runs.
SPEAKER_MAP: dict[tuple[str, str], dict] = {
    # Documented bulbul:v3 starting points (official best-practices doc)
    ("bulbul:v3", "bn-IN"): {"speaker": "rehan", "speaker_verified": True},
    ("bulbul:v3", "ta-IN"): {"speaker": "ratan", "speaker_verified": True},
    ("bulbul:v3", "te-IN"): {"speaker": "shubh", "speaker_verified": True},
    ("bulbul:v3", "mr-IN"): {"speaker": "ratan", "speaker_verified": True},
    ("bulbul:v3", "gu-IN"): {"speaker": "ratan", "speaker_verified": True},
    ("bulbul:v3", "kn-IN"): {"speaker": "shubh", "speaker_verified": True},
    ("bulbul:v3", "ml-IN"): {"speaker": "shubh", "speaker_verified": True},
    ("bulbul:v3", "pa-IN"): {"speaker": "mani", "speaker_verified": True},
    ("bulbul:v3", "od-IN"): {"speaker": "shubh", "speaker_verified": True},
    # Documented bulbul:v4-flash personas from Sarvam Voices catalog
    ("bulbul:v4-flash", "bn-IN"): {"speaker": "arnab_bn_conversation", "speaker_verified": True},
    ("bulbul:v4-flash", "ta-IN"): {"speaker": "gokul_ta_narration", "speaker_verified": True},
    ("bulbul:v4-flash", "te-IN"): {"speaker": "kavitha_te_narration", "speaker_verified": True},
    ("bulbul:v4-flash", "mr-IN"): {"speaker": "soham_mr_narration", "speaker_verified": True},
    ("bulbul:v4-flash", "gu-IN"): {"speaker": "pooja_gu_conversational", "speaker_verified": True},
    ("bulbul:v4-flash", "kn-IN"): {"speaker": "chaitra_kn_conversation", "speaker_verified": True},
    ("bulbul:v4-flash", "ml-IN"): {"speaker": "sreejith_ml_customer", "speaker_verified": True},
    ("bulbul:v4-flash", "pa-IN"): {"speaker": "anand_pa_customer", "speaker_verified": True},
    ("bulbul:v4-flash", "od-IN"): {"speaker": "ipsita_or_customer", "speaker_verified": True},
}


def load_and_validate_prompts(path: Path) -> list[dict]:
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    seen_ids: set[str] = set()
    seen_langs: set[str] = set()

    for row in rows:
        pid = row.get("id")
        lang = row.get("language")
        text = row.get("text", "")
        if not pid or not isinstance(pid, str):
            raise ValueError(f"Invalid prompt id: {pid!r}")
        if pid in seen_ids:
            raise ValueError(f"Duplicate prompt id: {pid}")
        if lang not in EXPECTED_LANGUAGES:
            raise ValueError(f"Unexpected language code: {lang!r}")
        if lang in seen_langs:
            raise ValueError(f"Duplicate language entry: {lang}")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Empty prompt text for id={pid}")
        if len(text) > MAX_TEXT_LENGTH:
            raise ValueError(f"Prompt {pid} exceeds MAX_TEXT_LENGTH ({MAX_TEXT_LENGTH})")
        seen_ids.add(pid)
        seen_langs.add(lang)

    missing = set(EXPECTED_LANGUAGES) - seen_langs
    if missing:
        raise ValueError(f"Dataset missing expected languages: {sorted(missing)}")
    return rows


def run_pilot(
    dataset_path: Path,
    output_dir: Path,
    *,
    dry_run: bool = False,
    with_stt: bool = False,
    load_env: bool = True,
    env_path: Path = ENV_DEFAULT,
    speaker_map: dict[tuple[str, str], dict] | None = None,
) -> list[dict]:
    prompts = load_and_validate_prompts(dataset_path)
    smap = SPEAKER_MAP if speaker_map is None else speaker_map
    results: list[dict] = []

    if dry_run:
        verified_count = 0
        for row in prompts:
            lang = row["language"]
            for model in MODELS:
                scfg = smap.get((model, lang), {"speaker": None, "speaker_verified": False})
                verified = bool(scfg.get("speaker_verified") and scfg.get("speaker"))
                if verified:
                    verified_count += 1
                results.append({
                    "id": row["id"],
                    "language": lang,
                    "stt_rest_code": REST_STT_CODES[lang],
                    "model": model,
                    "speaker": scfg.get("speaker"),
                    "speaker_verified": verified,
                    "prompt_chars": len(row["text"]),
                    "dry_run": True,
                    "with_stt": with_stt,
                    "tts_ok": None,
                    "stt_ok": None,
                })
        print(
            f"DRY RUN: {len(prompts)} prompts x {len(MODELS)} models = {len(results)} planned rows "
            f"(verified_speakers={verified_count}/{len(results)}, with_stt={with_stt}, 0 API calls, no files written)"
        )
        return results

    if load_env and env_path.exists():
        load_dotenv(dotenv_path=env_path, override=False)

    audio_dir = output_dir / "audio"
    stt = SarvamSTTAdapter() if with_stt else None

    for model in MODELS:
        tts = SarvamTTSAdapter(model=model)
        for row in prompts:
            lang = row["language"]
            scfg = smap.get((model, lang), {"speaker": None, "speaker_verified": False})
            speaker = scfg.get("speaker")
            verified = bool(scfg.get("speaker_verified") and speaker)

            record: dict = {
                "id": row["id"],
                "language": lang,
                "stt_rest_code": REST_STT_CODES[lang],
                "model": model,
                "speaker": speaker,
                "speaker_verified": verified,
                "prompt_chars": len(row["text"]),
                "prompt": row["text"],
                "tts_ok": None,
                "tts_latency_ms": None,
                "tts_request_id": None,
                "tts_error": None,
                "audio_file": None,
                "stt_ok": None,
                "stt_latency_ms": None,
                "stt_request_id": None,
                "transcript": None,
                "detected_language": None,
                "cer": None,
                "wer": None,
                "stt_error": None,
            }

            if not verified:
                record["tts_ok"] = False
                record["tts_error"] = "Skipped: speaker not verified for (model, language)."
                results.append(record)
                print(f"[{lang}] {model:<16} SKIPPED (unverified speaker)")
                continue

            tts_res = tts.synthesize(row["text"], language=lang, voice=speaker)
            record["tts_ok"] = tts_res.error is None and tts_res.audio is not None
            record["tts_latency_ms"] = round(tts_res.latency_ms, 2)
            record["tts_request_id"] = tts_res.metadata.get("request_id")
            record["tts_error"] = tts_res.error.message if tts_res.error else None

            if record["tts_ok"] and tts_res.audio is not None:
                audio_dir.mkdir(parents=True, exist_ok=True)
                fname = f"{model.replace(':', '-')}_{row['id']}.wav"
                wav_path = audio_dir / fname
                wav_path.write_bytes(tts_res.audio)
                record["audio_file"] = str(wav_path.relative_to(output_dir))

                if stt is not None:
                    stt_res = stt.transcribe(
                        tts_res.audio,
                        filename=fname,
                        content_type="audio/wav",
                        language=REST_STT_CODES[lang],
                    )
                    record["stt_ok"] = stt_res.error is None and stt_res.transcript is not None
                    record["stt_latency_ms"] = round(stt_res.latency_ms, 2)
                    record["stt_request_id"] = stt_res.metadata.get("request_id")
                    record["transcript"] = stt_res.transcript
                    record["detected_language"] = stt_res.metadata.get("detected_language")
                    record["stt_error"] = stt_res.error.message if stt_res.error else None
                    if record["stt_ok"] and stt_res.transcript is not None:
                        scores = evaluate_pair(row["text"], stt_res.transcript)
                        record["cer"] = scores.get("cer")
                        record["wer"] = scores.get("wer")

            results.append(record)
            status = "OK" if record["tts_ok"] else f"ERR:{record['tts_error']}"
            print(f"[{lang}] {model:<16} TTS={status} ({record['tts_latency_ms']} ms)")

    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "results.json"
    json_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    csv_path = output_dir / "results.csv"
    if results:
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
            writer.writeheader()
            writer.writerows(results)

    print(f"\nSaved: {json_path} and {csv_path}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 9-language BhashaBench TTS (+ optional STT) pilot.")
    parser.add_argument("--dataset", type=Path, default=DATASET_DEFAULT)
    parser.add_argument("--output-dir", type=Path, default=OUT_DEFAULT)
    parser.add_argument("--dry-run", action="store_true", help="Validate plan without API calls or output writes.")
    parser.add_argument("--with-stt", action="store_true", help="Transcribe generated WAVs with Saaras v4.")
    parser.add_argument("--no-env-file", action="store_true", help="Do not load backend/.env.")
    args = parser.parse_args()
    run_pilot(
        args.dataset,
        args.output_dir,
        dry_run=args.dry_run,
        with_stt=args.with_stt,
        load_env=not args.no_env_file,
    )


if __name__ == "__main__":
    main()
