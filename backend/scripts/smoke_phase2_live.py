"""Minimal live check of one Phase 2 product. The default is a dry run without API calls.

    python backend/scripts/smoke_phase2_live.py --product token_factory
    python backend/scripts/smoke_phase2_live.py --product token_factory --live

Only ``--live`` contacts Sarvam and uses credits. The API key comes from SARVAM_API_KEY or,
for live runs only, from ``backend/.env``.

Results go to ``outputs/phase2_integrations/live_smoke_<product>.json`` as ``live`` records,
with texts and request details in ``evidence/live_smoke_<product>/``. Existing results are
never overwritten. A call that failed with an answer from Sarvam is saved with its failure
status. A call without any answer (no connection, request timeout, model not listed) is only
printed, because there is no live response to record.
"""

import argparse
from collections.abc import Iterator
import os
from pathlib import Path
import sys

from dotenv import dotenv_values

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from app.adapters.dictate_adapter import DictateAdapter, DictateResult, evaluate_dictation  # noqa: E402
from app.adapters.token_factory_adapter import (  # noqa: E402
    CompletionResult,
    TokenFactoryAdapter,
    evaluate_completion,
)
from app.phase1_workflow import Evaluation, save_run  # noqa: E402


ROOT = BACKEND_DIR.parent
ENV_FILE = BACKEND_DIR / ".env"
OUTPUT_DIR = ROOT / "outputs" / "phase2_integrations"
PRODUCTS = ("token_factory", "dictate")
LANGUAGE = "hi-IN"

MODELS = ("sarvam-105b", "gemma4")
SOURCE_TEXT = "मेरा order 28 December को deliver होगा और total amount ₹1,499 है।"
PROMPT = (
    "इस sentence को formal Hindi में लिखिए। Date और amount मत बदलिए, और सिर्फ़ नया sentence लिखिए:\n" + SOURCE_TEXT
)

# Speech generated with Bulbul v3 from AUDIO_REFERENCE; no real speaker is involved.
AUDIO_FILE = ROOT / "datasets" / "synthetic_dictate_hi_en.wav"
AUDIO_REFERENCE = "आपका order 25 December को deliver होगा और total amount 1499 रुपये है।"
AUDIO_MODE = "codemix"

PLANS = {
    "token_factory": ["list the available models", *(f"chat completion: {model}" for model in MODELS)],
    "dictate": [f"transcribe {AUDIO_FILE.name} ({LANGUAGE}, mode {AUDIO_MODE})"],
}

# One finished operation: what to print, whether it succeeded, and the evaluation to save, if any.
Step = tuple[str, bool, Evaluation | None]


class SmokeTestError(Exception):
    """The run cannot start. It is raised before any API call."""


def run_name(product: str) -> str:
    return f"live_smoke_{product}"


def existing_results(product: str) -> list[Path]:
    name = run_name(product)
    return [path for path in (OUTPUT_DIR / f"{name}.json", OUTPUT_DIR / "evidence" / name) if path.exists()]


def load_api_key() -> None:
    """Make sure SARVAM_API_KEY is set, taking only that value from ``backend/.env`` if needed."""
    if os.environ.get("SARVAM_API_KEY", "").strip():
        return
    api_key = (dotenv_values(ENV_FILE).get("SARVAM_API_KEY") or "").strip()
    if not api_key:
        raise SmokeTestError("SARVAM_API_KEY is not set in the environment or in backend/.env.")
    os.environ["SARVAM_API_KEY"] = api_key


def describe(title: str, result: CompletionResult | DictateResult, evaluation: Evaluation | None) -> str:
    lines = [f"{title}: {'FAILED' if result.error else 'COMPLETED'}", f"  latency: {result.latency_ms:.0f} ms"]
    if result.error is not None:
        lines.append(f"  error: {result.error.kind}: {result.error.message}")
    if isinstance(result, DictateResult):
        values = {"transcript": result.transcript, "finished text": result.text}
    else:
        values = {"answer": result.text}
    if evaluation is None:
        lines.append("  not saved: Sarvam sent no response to this call")
    else:
        hidden = ("model", "latency_ms", "error_kind")
        values |= {name: value for name, value in evaluation.record.metrics.items() if name not in hidden}
    lines += [f"  {name}: {value}" for name, value in values.items() if value is not None]
    return "\n".join(lines)


def run_token_factory() -> Iterator[Step]:
    adapter = TokenFactoryAdapter()
    listing = adapter.list_models()
    if listing.error is None:
        yield f"available models: {', '.join(listing.models) or 'none'}", True, None
    else:
        yield f"model list: FAILED: {listing.error.kind}: {listing.error.message} Trying the models anyway.", False, None
    for result in adapter.compare(PROMPT, MODELS, listing.models):
        evaluation = evaluate_completion("smoke-hi-en-numeric", result, language=LANGUAGE, reference=SOURCE_TEXT)
        yield describe(result.model, result, evaluation), result.error is None, evaluation


def run_dictate() -> Iterator[Step]:
    result = DictateAdapter(mode=AUDIO_MODE).transcribe(
        AUDIO_FILE.read_bytes(), filename=AUDIO_FILE.name, content_type="audio/wav", language=LANGUAGE
    )
    evaluation = evaluate_dictation(AUDIO_FILE.stem, AUDIO_REFERENCE, result, language=LANGUAGE)
    yield describe(AUDIO_FILE.name, result, evaluation), result.error is None, evaluation


def run_live(product: str) -> int:
    """Run the planned calls and save every result that has a live response. Return the exit code."""
    if existing := existing_results(product):
        raise SmokeTestError(
            f"Results already exist: {', '.join(path.relative_to(OUTPUT_DIR).as_posix() for path in existing)}. "
            f"To run again, move {run_name(product)}.json and evidence/{run_name(product)} together to another folder."
        )
    if product == "dictate" and not AUDIO_FILE.is_file():
        raise SmokeTestError(f"The audio fixture {AUDIO_FILE.name} is missing.")
    load_api_key()

    completed = 0
    answered: list[Evaluation] = []
    try:
        for text, succeeded, evaluation in run_token_factory() if product == "token_factory" else run_dictate():
            completed += succeeded
            if evaluation is not None:
                answered.append(evaluation)
            print(text)
    finally:
        # Also after an interruption, so that paid results are kept.
        if answered:
            save_run(OUTPUT_DIR, run_name(product), answered)
            print(f"Saved {len(answered)} live records to {OUTPUT_DIR / run_name(product)}.json")
        else:
            print("No records were saved.")

    print(f"{completed} of {len(PLANS[product])} operations completed.")
    if product == "token_factory":
        print("The scores check dates, amounts and numbers only. One prompt cannot rank the models.")
    else:
        print("The scores compare text only. They do not measure audio quality.")
    return 0 if completed == len(PLANS[product]) else 1


def dry_run(product: str) -> None:
    """Show what a live run would do. It reads no .env file and writes nothing."""
    print(f"DRY RUN for {product}")
    print("Planned operations:")
    for number, operation in enumerate(PLANS[product], start=1):
        print(f"  {number}. {operation}")
    if product == "token_factory":
        print(f"Input: {len(PROMPT)} characters: {PROMPT}")
        print("A model that the API does not list is skipped.")
    else:
        size = f"{AUDIO_FILE.stat().st_size} bytes" if AUDIO_FILE.is_file() else "MISSING"
        print(f"Input: {AUDIO_FILE.relative_to(ROOT)} (synthetic speech, {size})")
        print(f"Reference: {AUDIO_REFERENCE}")
    note = " (exists: a live run would refuse to start)" if existing_results(product) else ""
    print(f"Output of a live run: {OUTPUT_DIR / run_name(product)}.json{note}")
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
            return run_live(args.product)
        dry_run(args.product)
        return 0
    except SmokeTestError as error:
        print(f"Not started: {error} No API calls were made.", file=sys.stderr)
        return 2


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    sys.exit(main())
