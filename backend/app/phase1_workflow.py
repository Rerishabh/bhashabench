"""Turn Mayura, Document AI, Saaras and Prism results into shared evaluation records.

Each function covers one product and can be used alone. Their ``Evaluation`` output can be
passed to ``judge``, which asks Prism about it and stores the answers as separate records,
so deterministic metrics are never changed by Prism.
"""

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path
import re
from typing import Any

from app.adapters.base import ProviderError, STTResult
from app.adapters.document_ai_adapter import (
    DocumentJob,
    document_blocks,
    document_tables,
    evaluate_document_extraction,
    validate_extracted_fields,
)
from app.adapters.mayura_adapter import TranslationResult, evaluate_translation_pair
from app.adapters.prism_adapter import (
    EvaluationQuestion,
    PrismAdapter,
    RoutingPolicy,
    acceptable_probability,
    route,
)
from app.metrics.evaluator import evaluate_pair
from app.metrics.schema import EvaluationRecord, save_records


@dataclass(frozen=True)
class Evaluation:
    """A record and the evidence behind it.

    ``checks`` holds deterministic pass/fail results. Any failure stops Prism from passing
    the record automatically.
    """

    record: EvaluationRecord
    evidence: Mapping[str, Any]
    checks: Mapping[str, bool]


def _error(error: ProviderError | None) -> dict[str, Any] | None:
    return None if error is None else asdict(error)


def evaluate_translation(input_id: str, result: TranslationResult, **expectations: Any) -> Evaluation:
    """Score a translation. ``expectations`` are the optional arguments of ``evaluate_translation_pair``."""
    metadata = result.metadata
    metrics: dict[str, Any] = {}
    checks: dict[str, bool] = {}
    if result.error is None:
        source_language = metadata["detected_source_language"] or metadata["source_language"]
        metrics = evaluate_translation_pair(
            result.source_text,
            result.translated_text,
            source_language=source_language,
            target_language=metadata["target_language"],
            **expectations,
        )
        checks["numeric_exact_match"] = metrics["numeric_exact_match"]
        if metrics["entity_accuracy"] is not None:
            checks["entities_preserved"] = metrics["entity_accuracy"] == 1.0
    record = EvaluationRecord(
        product="mayura",
        capability="translate",
        input_id=input_id,
        language=metadata["target_language"],
        evaluation_type="translation_preservation",
        metrics=metrics,
        status="failed" if result.error else "completed",
        evidence_path=None,
        mode=result.execution_mode,
    )
    evidence = {
        "source_text": result.source_text,
        "translated_text": result.translated_text,
        "metadata": dict(metadata),
        "latency_ms": result.latency_ms,
        "error": _error(result.error),
    }
    return Evaluation(record, evidence, checks)


def evaluate_extraction(
    input_id: str,
    job: DocumentJob,
    expected: Mapping[str, Any],
    *,
    schema: Mapping[str, Any] | None = None,
    language: str | None = None,
    **options: Any,
) -> Evaluation:
    """Score an Extract job. ``options`` are passed to ``evaluate_document_extraction``."""
    metrics: dict[str, Any] = {}
    checks: dict[str, bool] = {}
    if job.result is not None:
        metrics = evaluate_document_extraction(
            expected, job.result, annotations=job.annotations, language=language, **options
        )
        metrics["schema_problems"] = validate_extracted_fields(job.result, schema) if schema else None
        checks = {
            "extraction_exact_match": metrics["extraction_exact_match"],
            "all_pages_processed": job.status == "completed",
        }
    return _document_evaluation(
        input_id, job, "field_extraction", language, metrics, checks, {"expected": dict(expected)}
    )


def summarize_parse(input_id: str, job: DocumentJob, *, language: str | None = None) -> Evaluation:
    """Record a Parse job. It counts structure only; it does not measure text accuracy."""
    metrics = {}
    if job.documents is not None:
        metrics = {
            "pages": sum(len(document.get("pages") or ()) for document in job.documents),
            "blocks": len(document_blocks(job)),
            "tables": len(document_tables(job)),
        }
    return _document_evaluation(input_id, job, "document_structure", language, metrics, {}, {})


def _document_evaluation(
    input_id: str,
    job: DocumentJob,
    evaluation_type: str,
    language: str | None,
    metrics: dict[str, Any],
    checks: Mapping[str, bool],
    evidence: Mapping[str, Any],
) -> Evaluation:
    record = EvaluationRecord(
        product="document_ai",
        capability=job.operation,
        input_id=input_id,
        language=language,
        evaluation_type=evaluation_type,
        metrics=metrics,
        status=job.status,
        evidence_path=None,
        mode=job.execution_mode,
    )
    evidence = {
        **evidence,
        "result": job.result,
        "annotations": job.annotations,
        "job_id": job.job_id,
        "failure_code": job.failure_code,
        "latency_ms": job.latency_ms,
        "error": _error(job.error),
        "raw": job.raw,
    }
    return Evaluation(record, evidence, checks)


def evaluate_transcription(
    input_id: str, reference: str, result: STTResult, *, language: str, mode: str
) -> Evaluation:
    """Score a Saaras transcript. ``mode`` is required because ``STTResult`` does not say if it was live."""
    metrics: dict[str, Any] = {}
    checks: dict[str, bool] = {}
    if result.error is None:
        metrics = evaluate_pair(reference, result.transcript, language=language)
        checks["numeric_exact_match"] = metrics["numeric_exact_match"]
    record = EvaluationRecord(
        product="saaras",
        capability="transcribe",
        input_id=input_id,
        language=language,
        evaluation_type="transcription_accuracy",
        metrics=metrics,
        status="failed" if result.error else "completed",
        evidence_path=None,
        mode=mode,
    )
    evidence = {
        "reference": reference,
        "transcript": result.transcript,
        "metadata": dict(result.metadata),
        "latency_ms": result.latency_ms,
        "error": _error(result.error),
    }
    return Evaluation(record, evidence, checks)


_JUDGE_KEYS = ("source_text", "translated_text", "expected", "result", "reference", "transcript")


def judge(
    adapter: PrismAdapter,
    upstream: Evaluation,
    questions: Mapping[str, EvaluationQuestion],
    policy: RoutingPolicy,
) -> list[Evaluation]:
    """Ask Prism about an upstream evaluation and return one evaluation per question.

    Prism sees the texts or fields, not the deterministic scores, so its answers stay
    independent. A failed Prism call is recorded as ``failed`` and routed to human review.
    A record is live only if both Prism and the upstream result are.
    """
    source = upstream.record
    if source.status not in ("completed", "partially_completed"):
        raise ValueError("Only a completed upstream result can be judged.")
    state = {key: upstream.evidence[key] for key in _JUDGE_KEYS if key in upstream.evidence}
    result = adapter.decide(state, {name: item.question for name, item in questions.items()})
    modes = {adapter.execution_mode, source.mode}
    mode = next(name for name in ("offline_fixture", "imported", "live") if name in modes)

    evaluations = []
    for name, item in questions.items():
        answer = None if result.answers is None else result.answers[name]
        probability = acceptable_probability(item, answer)
        metrics = {
            "question_id": name,
            "question_type": item.question["type"],
            "upstream_product": source.product,
            "answer": None if answer is None else dict(answer),
            "acceptable_answers": sorted(item.acceptable),
            "acceptable_probability": probability,
            "prism_route": route(probability, policy),
            "route": route(probability, policy, upstream.checks.values()),
            "failed_checks": sorted(check for check, passed in upstream.checks.items() if not passed),
            "thresholds": asdict(policy),
        }
        record = EvaluationRecord(
            product="prism",
            capability="decision",
            input_id=source.input_id,
            language=source.language,
            evaluation_type="review_routing",
            metrics=metrics,
            status="failed" if result.error else "completed",
            evidence_path=None,
            mode=mode,
        )
        evidence = {
            "state": state,
            "question": dict(item.question),
            "metadata": dict(result.metadata),
            "latency_ms": result.latency_ms,
            "error": _error(result.error),
            "raw": result.raw,
        }
        evaluations.append(Evaluation(record, evidence, {}))
    return evaluations


def save_run(
    output_dir: str | Path, name: str, evaluations: Sequence[Evaluation], overwrite: bool = False
) -> list[EvaluationRecord]:
    """Write ``<name>.json`` and one evidence file per record, and return the saved records.

    Evidence holds the source texts and document contents, so do not publish it unchecked.
    """
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise ValueError("The run name may only have letters, digits, '-' and '_'.")
    output_dir = Path(output_dir)
    records_path = output_dir / f"{name}.json"
    if records_path.exists() and not overwrite:
        raise FileExistsError(f"{records_path.name} already exists.")
    evidence_dir = output_dir / "evidence" / name
    evidence_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for index, evaluation in enumerate(evaluations, start=1):
        path = evidence_dir / f"{index:03d}.json"
        path.write_text(json.dumps(evaluation.evidence, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        records.append(replace(evaluation.record, evidence_path=path.relative_to(output_dir).as_posix()))
    save_records(records_path, records)
    return records
