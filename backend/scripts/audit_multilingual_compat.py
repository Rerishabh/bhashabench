import inspect
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DATASET = ROOT / "datasets" / "multilingual_9lang_pilot.jsonl"
OUT = ROOT / "outputs" / "multilingual_compat_audit.json"
REST_CHAR_LIMIT = 2500

# Capability-specific codes (Odia differs on Realtime STT/Dictate/Dubbing)
LANG_MATRIX = {
    "bn-IN": {"tts": "bn-IN", "stt_rest": "bn-IN", "stt_batch": "bn-IN", "stt_realtime": "bn-IN"},
    "ta-IN": {"tts": "ta-IN", "stt_rest": "ta-IN", "stt_batch": "ta-IN", "stt_realtime": "ta-IN"},
    "te-IN": {"tts": "te-IN", "stt_rest": "te-IN", "stt_batch": "te-IN", "stt_realtime": "te-IN"},
    "mr-IN": {"tts": "mr-IN", "stt_rest": "mr-IN", "stt_batch": "mr-IN", "stt_realtime": "mr-IN"},
    "gu-IN": {"tts": "gu-IN", "stt_rest": "gu-IN", "stt_batch": "gu-IN", "stt_realtime": "gu-IN"},
    "kn-IN": {"tts": "kn-IN", "stt_rest": "kn-IN", "stt_batch": "kn-IN", "stt_realtime": "kn-IN"},
    "ml-IN": {"tts": "ml-IN", "stt_rest": "ml-IN", "stt_batch": "ml-IN", "stt_realtime": "ml-IN"},
    "pa-IN": {"tts": "pa-IN", "stt_rest": "pa-IN", "stt_batch": "pa-IN", "stt_realtime": "pa-IN"},
    "od-IN": {"tts": "od-IN", "stt_rest": "od-IN", "stt_batch": "od-IN", "stt_realtime": "or-IN"},
}

MODELS = {
    "bulbul:v3": {"speaker_kind": "short_id", "configured_speaker": None},
    "bulbul:v4-flash": {"speaker_kind": "persona_id", "configured_speaker": None},
}


def check_adapter_support() -> bool | None:
    """Inspect local SarvamTTSAdapter signature without making API calls."""
    try:
        from backend.app.adapters.sarvam_tts import SarvamTTSAdapter
        sig = inspect.signature(SarvamTTSAdapter.__init__)
        return bool(sig.parameters)
    except Exception:
        return None


def validate_speaker_format(model: str, speaker: str | None) -> bool | None:
    if speaker is None:
        return None
    if model == "bulbul:v3":
        return "_" not in speaker and speaker == speaker.lower()
    if model == "bulbul:v4-flash":
        return "_" in speaker and speaker == speaker.lower()
    return False


def build_audit(dataset_path: Path = DATASET) -> list[dict]:
    adapter_ok = check_adapter_support()
    rows = [json.loads(line) for line in dataset_path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    results = []
    for row in rows:
        lang = row["language"]
        caps = LANG_MATRIX.get(lang)
        prompt_len = len(row["text"])
        for model, mcfg in MODELS.items():
            speaker = mcfg["configured_speaker"]
            results.append({
                "id": row["id"],
                "language": lang,
                "prompt_status": row.get("prompt_status", "draft"),
                "native_reviewer_verified": bool(row.get("native_reviewer_verified", False)),
                "model": model,
                "tts_code": caps["tts"] if caps else None,
                "stt_rest_code": caps["stt_rest"] if caps else None,
                "stt_batch_code": caps["stt_batch"] if caps else None,
                "stt_realtime_code": caps["stt_realtime"] if caps else None,
                "speaker_kind": mcfg["speaker_kind"],
                "configured_speaker": speaker,
                "speaker_format_valid": validate_speaker_format(model, speaker),
                "prompt_chars": prompt_len,
                "within_rest_char_limit": prompt_len <= REST_CHAR_LIMIT,
                "documented_support": caps is not None,
                "adapter_support": adapter_ok,
                "speaker_verified": None,
                "locally_configured": False,
                "live_tested": False,
            })
    return results


def main() -> None:
    results = build_audit()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Audited {len(results)} model-language rows (0 API calls)")
    print(f"{'Lang':<6} {'Model':<16} {'TTS':<6} {'STT-R':<6} {'STT-B':<6} {'STT-RT':<6} {'Chars':>5} {'Doc':<5} {'Adpt':<5} {'SpkV':<5} {'Cfg':<5} {'Live'}")
    for r in results:
        print(
            f"{r['language']:<6} {r['model']:<16} {str(r['tts_code']):<6} "
            f"{str(r['stt_rest_code']):<6} {str(r['stt_batch_code']):<6} {str(r['stt_realtime_code']):<6} "
            f"{r['prompt_chars']:>5} {str(r['documented_support']):<5} {str(r['adapter_support']):<5} "
            f"{str(r['speaker_verified']):<5} {str(r['locally_configured']):<5} {str(r['live_tested'])}"
        )
    print(f"\nSaved: {OUT}")


if __name__ == "__main__":
    main()
