"""Minimal live check of Sarvam Voice Agents. The default is a dry run without API calls.

    python backend/scripts/smoke_phase3_live.py --product voice_agents
    python backend/scripts/smoke_phase3_live.py --product voice_agents --live

Only ``--live`` contacts Sarvam and uses credits. It holds one conversation. The settings
come from the environment or, for live runs only, from ``backend/.env``. The API key is
``SARVAM_VOICE_AGENT_API_KEY``; the ``SARVAM_API_KEY`` of the other products is not used.

The result goes to ``outputs/phase3_integrations/live_smoke_voice_agents.json`` as a ``live``
record, with the transcripts in ``evidence/live_smoke_voice_agents/``. An existing result is
never overwritten. A session that Sarvam answered but that failed is saved with that status.
A session without any answer is only printed, because there is no live response to record.

The exit code is 0 if the session completed and was scored, whatever the score is.
"""

import argparse
import asyncio
import os
from pathlib import Path
import sys

from dotenv import dotenv_values

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from app.adapters.voice_agents_adapter import (  # noqa: E402
    API_KEY_VARIABLE,
    CALL_SAMPLE_RATE,
    ENV_VARIABLES,
    INTERACTION_TYPE_VARIABLE,
    VERSION_VARIABLE,
    VOICE_NOTE_SAMPLE_RATE,
    VoiceAgentConfig,
    VoiceAgentConfigError,
    VoiceAgentsAdapter,
    VoiceNote,
    VoiceSession,
    evaluate_voice_session,
    load_voice_note,
)
from app.phase1_workflow import Evaluation, save_run  # noqa: E402


ROOT = BACKEND_DIR.parent
ENV_FILE = BACKEND_DIR / ".env"
OUTPUT_DIR = ROOT / "outputs" / "phase3_integrations"
PRODUCTS = ("voice_agents",)
RUN_NAME = "live_smoke_voice_agents"
LANGUAGE = "hi-IN"

# Speech generated with Bulbul v3 from AUDIO_REFERENCE; no real speaker is involved.
AUDIO_FILE = ROOT / "datasets" / "synthetic_dictate_hi_en.wav"
AUDIO_REFERENCE = "आपका order 25 December को deliver होगा और total amount 1499 रुपये है।"


class SmokeTestError(Exception):
    """The run cannot start. It is raised before any API call."""


def existing_results() -> list[Path]:
    return [path for path in (OUTPUT_DIR / f"{RUN_NAME}.json", OUTPUT_DIR / "evidence" / RUN_NAME) if path.exists()]


def load_settings() -> VoiceAgentConfig:
    """Read the settings, taking only the unset ones that are needed from ``backend/.env``."""
    environ = {name: os.environ.get(name, "").strip() for name in ENV_VARIABLES}
    key_source = "the environment" if environ[API_KEY_VARIABLE] else "backend/.env"
    if not all(environ.values()):
        file_values = dotenv_values(ENV_FILE)
        environ = {name: value or (file_values.get(name) or "") for name, value in environ.items()}
    try:
        config = VoiceAgentConfig.from_env(environ)
    except VoiceAgentConfigError as error:
        raise SmokeTestError(f"{error} Set these in the environment or in backend/.env.") from None
    # An old value in the environment hides a new one in the file.
    print(f"{API_KEY_VARIABLE} was read from {key_source}.")
    return config


def load_audio(sample_rate: int = VOICE_NOTE_SAMPLE_RATE) -> VoiceNote:
    try:
        return load_voice_note(AUDIO_FILE.read_bytes(), sample_rate=sample_rate)
    except OSError:
        raise SmokeTestError(f"The audio fixture {AUDIO_FILE.name} cannot be read.") from None
    except ValueError as error:
        raise SmokeTestError(f"The audio fixture {AUDIO_FILE.name} cannot be used: {error}") from None


def _summarize_events(events: list[dict[str, object]]) -> str:
    if not events:
        return "none"
    summary: list[str] = []
    for event in events:
        event_type = str(event.get("type", "unknown"))
        if event_type == "audio.pending" and summary and summary[-1].startswith("audio.pending"):
            count = int(summary[-1].removeprefix("audio.pending (x").removesuffix(")")) if " (x" in summary[-1] else 1
            summary[-1] = f"audio.pending (x{count + 1})"
        else:
            summary.append(event_type)
    return ", ".join(summary)


def describe(session: VoiceSession, evaluation: Evaluation | None) -> str:
    lines = [f"session: {'FAILED' if session.error else 'COMPLETED'}"]
    if session.error is not None:
        lines.append(f"  error: {session.error.kind}: {session.error.message}")
        details = {
            "HTTP status": session.error.status_code,
            "error code": session.metadata["error_code"],
            "failed step": session.metadata["failed_step"],
        }
        lines += [f"  {name}: {value}" for name, value in details.items() if value is not None]
        if session.error.kind == "authentication":
            lines.append(
                f"  check: {API_KEY_VARIABLE} must be an active key from Settings > API Key in the Voice Agents"
                " dashboard, for the same organization and workspace as the agent"
            )
    values = {
        "greeting": session.greeting,
        "user transcript": session.user_transcript,
        "agent transcript": session.agent_transcript,
    }
    if evaluation is None:
        lines.append("  not saved: Sarvam sent no response to this session")
        lines.append(f"  session ms: {session.session_ms:.1f}")
        lines.append(f"  events: {_summarize_events(session.metadata.get('events', []))}")
    else:
        shown = ("error_kind", "error_status_code", "error_code", "failed_step")
        values |= {name: value for name, value in evaluation.record.metrics.items() if name not in shown}
    lines += [f"  {name}: {value}" for name, value in values.items() if value is not None]
    if evaluation is not None and evaluation.checks:
        kept = evaluation.checks["expected_entities_preserved"]
        lines.append(f"preservation: {'all expected values kept' if kept else 'EXPECTED VALUES MISSING'}")
    return "\n".join(lines)


def run_live() -> int:
    """Hold one conversation and save it if Sarvam answered. Return the exit code."""
    if existing := existing_results():
        raise SmokeTestError(
            f"Results already exist: {', '.join(path.relative_to(OUTPUT_DIR).as_posix() for path in existing)}. "
            f"To run again, move {RUN_NAME}.json and evidence/{RUN_NAME} together to another folder."
        )
    config = load_settings()
    target_rate = CALL_SAMPLE_RATE if config.interaction_type.value == "call" else VOICE_NOTE_SAMPLE_RATE
    note = load_audio(sample_rate=target_rate)
    adapter = VoiceAgentsAdapter(config)
    session = asyncio.run(adapter.converse(note))
    evaluation = evaluate_voice_session(AUDIO_FILE.stem, AUDIO_REFERENCE, session, language=LANGUAGE)
    print(describe(session, evaluation))
    if evaluation is None:
        print("No records were saved.")
        return 1
    save_run(OUTPUT_DIR, RUN_NAME, [evaluation])
    print(f"Saved 1 live record to {OUTPUT_DIR / RUN_NAME}.json")
    print("The scores check dates, amounts and numbers only. One synthetic recording cannot rate an agent.")
    return 0 if evaluation.checks else 1


def dry_run() -> None:
    """Show what a live run would do. It reads no .env file and writes nothing."""
    interaction_type = os.environ.get(INTERACTION_TYPE_VARIABLE, "").strip() or "chat"
    target_rate = CALL_SAMPLE_RATE if interaction_type == "call" else VOICE_NOTE_SAMPLE_RATE
    note = load_audio(sample_rate=target_rate)
    operation = (
        "1 call session streaming PCM audio chunks"
        if interaction_type == "call"
        else f"1 {interaction_type} session with 1 voice note"
    )
    print("DRY RUN for voice_agents")
    print(f"Planned operation: {operation} (up to about 100 seconds)")
    print(f"Input: {AUDIO_FILE.relative_to(ROOT)} (synthetic speech, {note.duration_s:.1f} s, 16-bit mono PCM)")
    print(f"  resampled from {note.source_sample_rate} Hz to {note.sample_rate} Hz")
    print(f"Reference: {AUDIO_REFERENCE}")
    print("Settings in this environment (a live run also looks in backend/.env):")
    optional_variables = {VERSION_VARIABLE, INTERACTION_TYPE_VARIABLE}
    for name in ENV_VARIABLES:
        optional = " (optional)" if name in optional_variables else ""
        print(f"  {name}: {'set' if os.environ.get(name, '').strip() else 'not set'}{optional}")
    try:
        VoiceAgentConfig.from_env()
        print("  All settings have a valid form.")
    except VoiceAgentConfigError as error:
        print(f"  Not ready: {error}")
    print("The agent needs a committed version, Hindi, and an instruction to repeat the date and amount it hears:")
    print("  the recording states them but does not ask for a confirmation.")
    note_text = " (exists: a live run would refuse to start)" if existing_results() else ""
    print(f"Output of a live run: {OUTPUT_DIR / RUN_NAME}.json{note_text}")
    print("No API calls were made, no .env file was read and nothing was written. Use --live to run it.")


def main(argv: list[str] | None = None) -> int:
    # Without abbreviations, only the full "--live" can start a live run.
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    parser.add_argument("--product", choices=PRODUCTS, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="show the plan without API calls (default)")
    mode.add_argument("--live", action="store_true", help="call the Sarvam API and use credits")
    args = parser.parse_args(argv)

    try:
        if args.live:
            return run_live()
        dry_run()
        return 0
    except SmokeTestError as error:
        print(f"Not started: {error} No API calls were made.", file=sys.stderr)
        return 2


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    sys.exit(main())
