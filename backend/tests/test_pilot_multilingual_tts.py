import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.scripts.pilot_multilingual_tts import (
    EXPECTED_LANGUAGES,
    REST_STT_CODES,
    load_and_validate_prompts,
    run_pilot,
)


def test_prompts_cover_all_nine_languages():
    rows = load_and_validate_prompts(ROOT / "datasets" / "multilingual_9lang_pilot.jsonl")
    assert len(rows) == 9
    assert {r["language"] for r in rows} == set(EXPECTED_LANGUAGES)


def test_odia_rest_stt_code():
    assert REST_STT_CODES["od-IN"] == "od-IN"


def test_dry_run_has_no_side_effects(tmp_path: Path):
    out_dir = tmp_path / "pilot_out"
    rows = run_pilot(
        ROOT / "datasets" / "multilingual_9lang_pilot.jsonl",
        out_dir,
        dry_run=True,
        with_stt=True,
        load_env=False,
    )
    assert len(rows) == 18
    assert not out_dir.exists()
    assert all(r["tts_ok"] is None and r["stt_ok"] is None for r in rows)
    assert all(r["speaker_verified"] is True for r in rows)
