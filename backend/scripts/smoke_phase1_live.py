"""Minimal live check of one Phase 1 product. The default is a dry run without API calls.

    python backend/scripts/smoke_phase1_live.py --product mayura
    python backend/scripts/smoke_phase1_live.py --product mayura --live

Only ``--live`` contacts Sarvam and uses credits. The API key comes from SARVAM_API_KEY or,
for live runs only, from ``backend/.env``.

Results go to ``outputs/phase1_integrations/live_smoke_<product>.json`` as ``live`` records,
with texts, latency and request details in ``evidence/live_smoke_<product>/``. Existing
results are never overwritten. A call that failed with an answer from Sarvam is saved with its
failure status. A call without any answer (no connection, request timeout) is only printed,
because there is no live response to record.
"""

import argparse
from collections.abc import Iterator, Mapping
from dataclasses import replace
import json
import os
from pathlib import Path
import sys
from typing import Any

from dotenv import dotenv_values

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from app.adapters.document_ai_adapter import DocumentAIAdapter  # noqa: E402
from app.adapters.mayura_adapter import MayuraAdapter  # noqa: E402
from app.adapters.prism_adapter import UNCALIBRATED_POLICY, EvaluationQuestion, PrismAdapter  # noqa: E402
from app.metrics.numeric import extract_numeric_entities  # noqa: E402
from app.metrics.schema import EvaluationRecordError, load_records  # noqa: E402
from app.phase1_workflow import (  # noqa: E402
    Evaluation,
    evaluate_extraction,
    evaluate_translation,
    judge,
    save_run,
    summarize_parse,
)


ROOT = BACKEND_DIR.parent
ENV_FILE = BACKEND_DIR / ".env"
OUTPUT_DIR = ROOT / "outputs" / "phase1_integrations"
PRODUCTS = ("mayura", "document_ai", "prism")

SOURCE_TEXT = "The appointment is on 28 December. The amount is ₹1499."
SOURCE_LANGUAGE = "en-IN"
TARGET_LANGUAGES = ("hi-IN", "ta-IN")

INVOICE_FILE = ROOT / "datasets" / "synthetic_invoice.png"
INVOICE_ID = "synthetic-invoice"
EXPECTED_INVOICE = {
    "invoice_number": "INV-2026-001",
    "invoice_date": "28 December 2026",
    "currency": "INR",
    "total_amount": "₹1499",
    "vendor": "Example Supplies",
}
INVOICE_TYPES = {"invoice_date": "date", "total_amount": "amount", "vendor": "entity"}
INVOICE_SCHEMA = {
    "type": "object",
    "properties": {
        "invoice_number": {"type": "string", "description": "Invoice number"},
        "invoice_date": {"type": "string", "description": "Invoice date, as printed"},
        "currency": {"type": "string", "description": "Three-letter currency code"},
        "total_amount": {"type": "string", "description": "Total amount, as printed"},
        "vendor": {"type": "string", "description": "Vendor name"},
    },
}

PRISM_QUESTIONS = {
    "date_and_amount_preserved": EvaluationQuestion(
        {
            "type": "noul",
            "instructions": (
                "Compare the source (source_text or expected) with the output (translated_text or result). Does the "
                "output keep both the date and the monetary amount of the source? Differences in language, script or "
                "number formatting do not matter."
            ),
        },
        frozenset({"yes"}),
    ),
    "preservation_quality": EvaluationQuestion(
        {
            "type": "score",
            "instructions": (
                "Compare the source (source_text or expected) with the output (translated_text or result). How well "
                "does the output keep the date and the monetary amount of the source?"
            ),
            "criteria": [
                "The date and the amount are both wrong or missing",
                "The date or the amount is wrong or missing",
                "Both are present, but one is ambiguous or misleading",
                "Both are kept with the same value, whatever the language or formatting",
            ],
        },
        frozenset({"3"}),
    ),
}

PLANS = {
    "mayura": [f"translate {SOURCE_LANGUAGE} -> {language}" for language in TARGET_LANGUAGES],
    "document_ai": [
        "submit a parse job, poll it, then fetch its result if it completed",
        "submit an extract job, poll it, then fetch its result if it completed",
    ],
    "prism": [f"{item.question['type']} decision: {name}" for name, item in PRISM_QUESTIONS.items()],
}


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


def load_upstream(path: Path) -> Evaluation:
    """Load the first successful live translation or extraction of a records file.

    The ``live`` label is trusted: a file edited by hand cannot be told from a real one.
    """
    try:
        records = load_records(path)
    except (OSError, EvaluationRecordError) as error:
        raise SmokeTestError(f"The evidence file cannot be read: {error}") from None
    if other_modes := {record.mode for record in records} - {"live"}:
        raise SmokeTestError(f"The evidence file must hold only live records, not {', '.join(sorted(other_modes))}.")
    upstream = [
        record
        for record in records
        if (record.product, record.capability) in (("mayura", "translate"), ("document_ai", "extract"))
    ]
    if not upstream:
        raise SmokeTestError("The evidence file has no Mayura translation or Document AI extraction.")
    record = next((record for record in upstream if record.status == "completed"), None)
    if record is None:
        raise SmokeTestError("Every upstream result in the evidence file failed or is incomplete.")

    folder = path.resolve().parent
    try:
        evidence_path = (folder / (record.evidence_path or "")).resolve()
        if not evidence_path.is_relative_to(folder):
            raise ValueError
        evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise SmokeTestError(f"The saved output of {record.input_id} is missing or unreadable.") from None
    if not isinstance(evidence, Mapping) or evidence.get("error") is not None:
        raise SmokeTestError(f"The saved output of {record.input_id} is not a successful result.")

    if record.product == "mayura":
        source, output = evidence.get("source_text"), evidence.get("translated_text")
        is_usable = isinstance(source, str) and isinstance(output, str) and bool(output.strip())
        kinds = {key.split(":")[0] for key in extract_numeric_entities(source)} if is_usable else set()
        is_usable = {"DATE", "INR"} <= kinds
        check = "numeric_exact_match"
    else:
        expected, output = evidence.get("expected"), evidence.get("result")
        is_usable = isinstance(output, Mapping) and bool(output) and isinstance(expected, Mapping)
        is_usable = is_usable and {"invoice_date", "total_amount"} <= expected.keys()
        check = "extraction_exact_match"
    if not is_usable:
        raise SmokeTestError(f"The saved output of {record.input_id} lacks the texts or fields with a date and amount.")
    if not isinstance(record.metrics.get(check), bool):
        raise SmokeTestError(f"The record of {record.input_id} has no {check} result.")
    return Evaluation(record, evidence, {check: record.metrics[check]})


def run_mayura() -> Iterator[Evaluation]:
    adapter = MayuraAdapter()
    for language in TARGET_LANGUAGES:
        result = adapter.translate(SOURCE_TEXT, source_language=SOURCE_LANGUAGE, target_language=language)
        yield evaluate_translation(f"smoke-{language}", result)


def run_document_ai() -> Iterator[Evaluation]:
    adapter = DocumentAIAdapter()
    arguments = {"filename": INVOICE_FILE.name, "content_type": "image/png", "language": SOURCE_LANGUAGE}
    document = INVOICE_FILE.read_bytes()
    for operation in ("parse", "extract"):
        if operation == "parse":
            job = adapter.submit_parse(document, **arguments)
        else:
            job = adapter.submit_extract(document, schema=INVOICE_SCHEMA, **arguments)
        if job.error is None:
            # Printed at once, so that the job can be traced even if the run is interrupted.
            print(f"{operation}: job {job.job_id} {job.status}, waiting up to {adapter.poll_timeout_s:.0f} s")
            submitted = job
            job = adapter.collect(submitted.job_id, operation)
            job = replace(
                job,
                latency_ms=submitted.latency_ms + job.latency_ms,
                raw={**(submitted.raw or {}), **(job.raw or {})},
            )
        if operation == "parse":
            yield summarize_parse(INVOICE_ID, job, language=SOURCE_LANGUAGE)
        else:
            yield evaluate_extraction(
                INVOICE_ID, job, EXPECTED_INVOICE, schema=INVOICE_SCHEMA, language=SOURCE_LANGUAGE,
                field_types=INVOICE_TYPES,
            )


def run_prism(upstream: Evaluation, evidence_path: Path) -> Iterator[Evaluation]:
    adapter = PrismAdapter()
    source = {
        "records_file": evidence_path.name,
        "evidence_path": upstream.record.evidence_path,
        "deterministic_checks": dict(upstream.checks),
    }
    for name, question in PRISM_QUESTIONS.items():
        decision = judge(adapter, upstream, {name: question}, UNCALIBRATED_POLICY)[0]
        metrics = {**decision.record.metrics, "thresholds_calibrated": False}
        yield replace(
            decision,
            record=replace(decision.record, metrics=metrics),
            evidence={**decision.evidence, "upstream": source},
        )


def has_response(evaluation: Evaluation) -> bool:
    """Whether Sarvam answered at least one request of this evaluation."""
    error = evaluation.evidence["error"]
    return (
        error is None
        or error["status_code"] is not None
        or error["kind"] == "invalid_response"
        or evaluation.evidence.get("job_id") is not None
    )


def describe(evaluation: Evaluation) -> str:
    record, evidence = evaluation.record, evaluation.evidence
    lines = [f"{record.capability} {record.input_id} ({record.language}): {record.status.upper()}"]

    def add(label: str, value: Any) -> None:
        if value is not None:
            lines.append(f"  {label}: {value}")

    add("latency", f"{evidence['latency_ms']:.0f} ms")
    add("request ID", evidence.get("metadata", {}).get("request_id"))
    add("job ID", evidence.get("job_id"))
    if evidence["error"] is not None:
        add("error", f"{evidence['error']['kind']}: {evidence['error']['message']}")
        add("failure code", evidence.get("failure_code"))
    add("translation", evidence.get("translated_text"))
    for name in (
        "numeric_f1", "numeric_reference_entities", "numeric_hypothesis_entities", "pages", "blocks", "tables",
        "extraction_f1", "date_accuracy", "amount_accuracy", "incomplete_required_fields", "question_id", "answer",
        "acceptable_probability", "failed_checks", "route",
    ):
        add(name, record.metrics.get(name))
    if not has_response(evaluation):
        lines.append("  not saved: Sarvam sent no response")
    return "\n".join(lines)


def run_live(product: str, evidence_path: Path | None) -> int:
    """Run the planned calls and save every result that has a live response. Return the exit code."""
    if existing := existing_results(product):
        raise SmokeTestError(
            f"Results already exist: {', '.join(path.relative_to(OUTPUT_DIR).as_posix() for path in existing)}. "
            f"To run again, move {run_name(product)}.json and evidence/{run_name(product)} together to another folder."
        )
    if product == "prism":
        if evidence_path is None:
            raise SmokeTestError("Prism needs --evidence with a successful live Mayura or Document AI records file.")
        upstream = load_upstream(evidence_path)
        load_api_key()
        steps = run_prism(upstream, evidence_path)
    else:
        if product == "document_ai" and not INVOICE_FILE.is_file():
            raise SmokeTestError(f"The invoice fixture {INVOICE_FILE.name} is missing.")
        load_api_key()
        steps = run_mayura() if product == "mayura" else run_document_ai()

    evaluations: list[Evaluation] = []
    try:
        for evaluation in steps:
            evaluations.append(evaluation)
            print(describe(evaluation))
    finally:
        # Also after an interruption, so that paid results are kept.
        if answered := [evaluation for evaluation in evaluations if has_response(evaluation)]:
            save_run(OUTPUT_DIR, run_name(product), answered)
            print(f"Saved {len(answered)} live records to {OUTPUT_DIR / run_name(product)}.json")
        else:
            print("No records were saved.")

    completed = sum(evaluation.record.status == "completed" for evaluation in evaluations)
    print(f"{completed} of {len(PLANS[product])} operations completed.")
    if product == "prism":
        print("Routes use uncalibrated placeholder thresholds; Prism probabilities do not guarantee correctness.")
    else:
        print("These scores check dates, amounts or fields only, not overall quality.")
    return 0 if completed == len(PLANS[product]) else 1


def dry_run(product: str, evidence_path: Path | None) -> None:
    """Show what a live run would do. It reads no .env file and writes nothing."""
    print(f"DRY RUN for {product}")
    print("Planned operations:")
    for number, operation in enumerate(PLANS[product], start=1):
        print(f"  {number}. {operation}")
    if product == "mayura":
        print(f"Input: {len(SOURCE_TEXT)} characters: {SOURCE_TEXT}")
    elif product == "document_ai":
        size = f"{INVOICE_FILE.stat().st_size} bytes" if INVOICE_FILE.is_file() else "MISSING"
        print(f"Input: {INVOICE_FILE.relative_to(ROOT)} (synthetic, {size})")
        print(f"Expected fields: {', '.join(f'{name}={value}' for name, value in EXPECTED_INVOICE.items())}")
    elif evidence_path is None:
        print("Input: none. A live run needs --evidence with a live Mayura or Document AI records file.")
    else:
        record = load_upstream(evidence_path).record
        print(f"Input: {record.product} {record.capability} result {record.input_id} from {evidence_path.name}")
    if product == "prism":
        policy = UNCALIBRATED_POLICY
        print(f"Thresholds: pass {policy.pass_at}, fail {policy.fail_at} (uncalibrated placeholders)")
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
    parser.add_argument("--evidence", type=Path, help="Prism only: live Mayura or Document AI records file")
    args = parser.parse_args(argv)
    if args.evidence is not None and args.product != "prism":
        parser.error("--evidence is only for --product prism")

    try:
        if args.live:
            return run_live(args.product, args.evidence)
        dry_run(args.product, args.evidence)
        return 0
    except SmokeTestError as error:
        print(f"Not started: {error} No API calls were made.", file=sys.stderr)
        return 2


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    sys.exit(main())
