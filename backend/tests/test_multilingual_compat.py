import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.scripts.audit_multilingual_compat import (
    LANG_MATRIX,
    REST_CHAR_LIMIT,
    build_audit,
    validate_speaker_format,
)


def test_odia_capability_split():
    od = LANG_MATRIX["od-IN"]
    assert od["tts"] == "od-IN"
    assert od["stt_rest"] == "od-IN"
    assert od["stt_batch"] == "od-IN"
    assert od["stt_realtime"] == "or-IN"


def test_speaker_format_validation():
    assert validate_speaker_format("bulbul:v3", "shubh") is True
    assert validate_speaker_format("bulbul:v3", "shubh_enhi_ads") is False
    assert validate_speaker_format("bulbul:v3", "Shubh") is False
    assert validate_speaker_format("bulbul:v4-flash", "shubh_enhi_ads") is True
    assert validate_speaker_format("bulbul:v4-flash", "shubh") is False
    assert validate_speaker_format("bulbul:v4-flash", None) is None


def test_audit_rows_are_honest_and_complete():
    rows = build_audit()
    assert len(rows) == 18  # 9 languages x 2 public TTS models
    langs = {r["language"] for r in rows}
    assert langs == set(LANG_MATRIX.keys())
    for r in rows:
        assert r["prompt_status"] == "draft"
        assert r["native_reviewer_verified"] is False
        assert r["within_rest_char_limit"] is True
        assert r["prompt_chars"] <= REST_CHAR_LIMIT
        assert r["documented_support"] is True
        assert r["speaker_verified"] is None
        assert r["locally_configured"] is False
        assert r["live_tested"] is False
