"""Document AI (Sarvam Vision) adapter and deterministic extraction scoring.

Contract: ``client.doc_ai`` in sarvamai 0.1.52. ``parse`` and ``extract`` submit a job
(``POST /doc-ai/v1/job/parse`` and ``/extract``), ``get_status`` polls it and
``get_results`` returns the output as JSON.

A submitted job is not a result: output is fetched only for ``completed`` and
``partially_completed`` jobs. Results also exist for failed jobs, so the job status, not
the HTTP status, decides success.
"""

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date
from decimal import Decimal
import json
import re
import time
from typing import Any
import unicodedata

from app.metrics.evaluator import normalize_text
from app.metrics.numeric import extract_numeric_entities, normalize_digits

from .base import ProviderError
from .sarvam_common import call_error, invalid_request, request_options, resolve_client, to_plain
from .sarvam_stt import elapsed_ms, provider_error


LANGUAGES = frozenset(
    f"{code}-IN"
    for code in "as bn brx doi en gu hi kn kok ks mai ml mni mr ne od pa sa sat sd ta te ur".split()
)
MAX_FILE_BYTES = 100 * 1024 * 1024
MAX_SCHEMA_BYTES = 1024 * 1024
MAX_SCHEMA_DEPTH = 12
MAX_INSTRUCTION_CHARACTERS = 8000

# API job states and the lifecycle names used here. "timeout" and "error" are added locally.
_STATUSES = {
    "pending": "submitted",
    "accepted": "submitted",
    "running": "processing",
    "completed": "completed",
    "partially_completed": "partially_completed",
    "failed": "failed",
    "rejected": "rejected",
}
_WITH_RESULTS = ("completed", "partially_completed")
_RESULT_TYPES = {"parse": "digitise", "extract": "extract"}
_PARSE_OPTIONS = {
    "output_format": (None, "html", "md", "json"),
    "content_type": (None, "printed", "handwritten", "mixed"),
}


@dataclass(frozen=True)
class DocumentJob:
    """State of one job.

    Attributes:
        operation: ``parse`` or ``extract``.
        status: ``submitted``, ``processing``, ``completed``, ``partially_completed``,
            ``failed``, ``rejected``, ``timeout`` (still running when polling stopped) or
            ``error`` (a request failed, so the state is unknown).
        job_id: Job identifier. After ``timeout`` or ``error``, pass it to ``collect`` to resume.
        result: Extracted fields (``extract`` only).
        annotations: Confidence and sources in the shape of ``result`` (``extract`` only).
        documents: Input documents; for ``parse``, with pages and blocks.
        failure_code: Machine-readable reason for a failed or rejected job.
        latency_ms: Time from the first request to the last, including polling.
        raw: Unmodified status and result responses, for evidence. They hold document content.
        error: The failure, or None.
        execution_mode: ``live`` or ``offline_fixture``.
    """

    operation: str
    status: str
    execution_mode: str
    job_id: str | None = None
    result: Mapping[str, Any] | None = None
    annotations: Mapping[str, Any] | None = None
    documents: Sequence[Mapping[str, Any]] | None = None
    failure_code: str | None = None
    latency_ms: float = 0.0
    raw: Mapping[str, Any] | None = None
    error: ProviderError | None = None


def schema_problem(schema: Any, depth: int = 0) -> str | None:
    """Return why a JSON Schema breaks the documented Extract rules, or None."""
    if depth == 0 and (not isinstance(schema, Mapping) or schema.get("type") != "object"):
        return "The schema root must have type 'object'."
    if depth > MAX_SCHEMA_DEPTH:
        return f"The schema is nested deeper than {MAX_SCHEMA_DEPTH} levels."
    if not isinstance(schema, Mapping):
        return "Every schema field must be an object with a type."
    kind = schema.get("type")
    if kind == "object":
        properties = schema.get("properties")
        if not isinstance(properties, Mapping) or not properties:
            return "Schema objects need non-empty properties."
        return next(filter(None, (schema_problem(child, depth + 1) for child in properties.values())), None)
    if kind == "array":
        return schema_problem(schema["items"], depth + 1) if "items" in schema else "Schema arrays need items."
    if kind not in ("string", "number", "integer", "boolean"):
        return "Every schema field needs a supported type."
    return None


class DocumentAIAdapter:
    """Parse documents and extract fields; failures are returned, not raised.

    ``parse`` and ``extract`` submit a job and wait for it. ``submit_parse``,
    ``submit_extract``, ``get_status`` and ``collect`` run the same steps separately.
    A failed request ends the wait without a retry unless ``max_retries`` is set.
    """

    def __init__(
        self,
        poll_interval_s: float = 5.0,
        poll_timeout_s: float = 300.0,
        max_retries: int = 0,
        timeout_s: float = 60.0,
        client: Any | None = None,
        execution_mode: str | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if poll_interval_s <= 0 or poll_timeout_s < 0:
            raise ValueError("poll_interval_s must be positive and poll_timeout_s must not be negative.")
        self.poll_interval_s = poll_interval_s
        self.poll_timeout_s = poll_timeout_s
        self.options = request_options(max_retries, timeout_s)
        self.client, self.execution_mode = resolve_client(client, execution_mode)
        self._sleep = sleep
        self._clock = clock

    def submit_parse(
        self,
        document: bytes,
        *,
        filename: str,
        content_type: str,
        language: str | None = None,
        output_format: str | None = None,
        text_type: str | None = None,
        idempotency_key: str | None = None,
    ) -> DocumentJob:
        """Submit a Parse job. ``text_type`` is the API's ``content_type`` (printed, handwritten, mixed)."""
        options = {"output_format": output_format, "content_type": text_type}
        problem = next(
            (f"Unsupported value for {name}." for name, value in options.items() if value not in _PARSE_OPTIONS[name]),
            None,
        )
        return self._submit("parse", document, filename, content_type, language, idempotency_key, options, problem)

    def submit_extract(
        self,
        document: bytes,
        *,
        filename: str,
        content_type: str,
        schema: Mapping[str, Any],
        language: str | None = None,
        instructions: str | None = None,
        extraction_mode: str = "basic",
        idempotency_key: str | None = None,
    ) -> DocumentJob:
        """Submit an Extract job. ``schema`` is a dict; it is sent as the JSON string the API needs."""
        problem = schema_problem(schema)
        schema_json = None
        if problem is None:
            try:
                schema_json = json.dumps(schema, ensure_ascii=False, allow_nan=False)
            except (TypeError, ValueError):
                problem = "The schema must be JSON serializable."
        if schema_json is not None and len(schema_json.encode("utf-8")) > MAX_SCHEMA_BYTES:
            problem = "The schema exceeds 1 MiB."
        elif instructions is not None and len(instructions) > MAX_INSTRUCTION_CHARACTERS:
            problem = problem or f"Instructions exceed {MAX_INSTRUCTION_CHARACTERS} characters."
        elif extraction_mode not in ("basic", "advanced"):
            problem = problem or "Unsupported value for extraction_mode."
        options = {"schema": schema_json, "instructions": instructions, "mode": extraction_mode}
        return self._submit("extract", document, filename, content_type, language, idempotency_key, options, problem)

    def get_status(self, job_id: str, operation: str) -> DocumentJob:
        """Fetch the job state once, without its output."""
        started = time.perf_counter()
        job = DocumentJob(operation, "error", self.execution_mode, job_id=job_id)
        try:
            data = to_plain(self.client.doc_ai.get_status(job_id=job_id, request_options=self.options))
        except Exception as exception:
            return replace(job, latency_ms=elapsed_ms(started), error=call_error(exception))
        job = replace(job, latency_ms=elapsed_ms(started), raw={"status": data})
        status = _STATUSES.get(str((data or {}).get("status")))
        if status is None:
            return replace(job, error=provider_error("invalid_response"))
        if status not in ("failed", "rejected"):
            return replace(job, status=status)
        failure = data.get("error") if isinstance(data.get("error"), Mapping) else {}
        code = failure.get("code")
        return replace(
            job,
            status=status,
            failure_code=code if isinstance(code, str) else None,
            error=ProviderError(
                kind=f"job_{status}",
                status_code=None,
                message=f"Document AI reported the job as {status}.",
                retryable=failure.get("retryable") is True,
            ),
        )

    def collect(self, job_id: str, operation: str) -> DocumentJob:
        """Poll a submitted job until it ends or ``poll_timeout_s`` passes, then fetch its output."""
        started = time.perf_counter()
        deadline = self._clock() + self.poll_timeout_s
        while True:
            job = self.get_status(job_id, operation)
            if job.status not in ("submitted", "processing"):
                break
            if self._clock() + self.poll_interval_s > deadline:
                error = ProviderError("timeout", None, "The Document AI job did not finish in time.", True)
                job = replace(job, status="timeout", error=error)
                break
            self._sleep(self.poll_interval_s)
        if job.status in _WITH_RESULTS:
            job = self._fetch_results(job)
        return replace(job, latency_ms=elapsed_ms(started))

    def parse(self, document: bytes, **arguments: Any) -> DocumentJob:
        """Run ``submit_parse`` and ``collect``."""
        return self._finish(self.submit_parse(document, **arguments))

    def extract(self, document: bytes, **arguments: Any) -> DocumentJob:
        """Run ``submit_extract`` and ``collect``."""
        return self._finish(self.submit_extract(document, **arguments))

    def _finish(self, submitted: DocumentJob) -> DocumentJob:
        if submitted.error is not None:
            return submitted
        job = self.collect(submitted.job_id, submitted.operation)
        return replace(job, latency_ms=submitted.latency_ms + job.latency_ms)

    def _submit(
        self,
        operation: str,
        document: bytes,
        filename: str,
        content_type: str,
        language: str | None,
        idempotency_key: str | None,
        options: Mapping[str, Any],
        problem: str | None,
    ) -> DocumentJob:
        job = DocumentJob(operation, "error", self.execution_mode)
        if not document:
            problem = "The document must not be empty."
        elif len(document) > MAX_FILE_BYTES:
            problem = "The document exceeds 100 MiB."
        elif language is not None and language not in LANGUAGES:
            problem = "The language is not supported by Document AI."
        if problem is not None:
            return replace(job, error=invalid_request(problem))

        arguments = {**options, "language": language, "idempotency_key": idempotency_key}
        started = time.perf_counter()
        try:
            data = to_plain(
                getattr(self.client.doc_ai, operation)(
                    file=[(filename, document, content_type)],
                    request_options=self.options,
                    **{name: value for name, value in arguments.items() if value is not None},
                )
            )
        except Exception as exception:
            return replace(job, latency_ms=elapsed_ms(started), error=call_error(exception))
        job = replace(job, latency_ms=elapsed_ms(started), raw={"submission": data})
        job_id = (data or {}).get("job_id")
        if not isinstance(job_id, str) or not job_id:
            return replace(job, error=provider_error("invalid_response"))
        return replace(job, job_id=job_id, status="submitted")

    def _fetch_results(self, job: DocumentJob) -> DocumentJob:
        try:
            data = to_plain(self.client.doc_ai.get_results(job.job_id, request_options=self.options))
        except Exception as exception:
            return replace(job, status="error", error=call_error(exception))
        data = data or {}
        job = replace(job, raw={**job.raw, "results": data})
        is_extract = job.operation == "extract"
        is_valid = data.get("type") == _RESULT_TYPES[job.operation] and (
            isinstance(data.get("result"), Mapping) and isinstance(data.get("annotations"), Mapping)
            if is_extract
            else isinstance(data.get("documents"), list)
        )
        if not is_valid:
            return replace(job, status="error", error=provider_error("invalid_response"))
        return replace(
            job,
            result=data["result"] if is_extract else None,
            annotations=data["annotations"] if is_extract else None,
            documents=data.get("documents"),
        )


def document_blocks(job: DocumentJob) -> list[dict[str, Any]]:
    """List Parse blocks in reading order, each with its ``filename`` and ``page_num``."""
    blocks = []
    for document in job.documents or ():
        for page in sorted(document.get("pages") or (), key=lambda item: item.get("page_num") or 0):
            for block in sorted(page.get("blocks") or (), key=lambda item: item.get("reading_order") or 0):
                blocks.append({"filename": document.get("filename"), "page_num": page.get("page_num"), **block})
    return blocks


def document_tables(job: DocumentJob) -> list[dict[str, Any]]:
    """List Parse table blocks. ``text`` keeps the HTML table, including merged cells."""
    return [block for block in document_blocks(job) if block.get("layout_tag") == "table"]


def validate_extracted_fields(result: Any, schema: Mapping[str, Any], path: str = "") -> list[str]:
    """List fields that are absent, unexpected or of the wrong type. ``null`` means not found and is valid."""
    if result is None:
        return []
    name = path or "result"
    kind = schema.get("type")
    if kind == "object":
        if not isinstance(result, Mapping):
            return [f"{name}: expected object"]
        properties = schema["properties"]
        problems = [f"{path}{'.' if path else ''}{key}: unexpected field" for key in result if key not in properties]
        for key, child in properties.items():
            child_path = f"{path}.{key}" if path else key
            problems += (
                validate_extracted_fields(result[key], child, child_path)
                if key in result
                else [f"{child_path}: missing"]
            )
        return problems
    if kind == "array":
        if not isinstance(result, list):
            return [f"{name}: expected array"]
        return [
            problem
            for index, item in enumerate(result)
            for problem in validate_extracted_fields(item, schema["items"], f"{path}[{index}]")
        ]
    types = {"string": str, "boolean": bool, "integer": int, "number": (int, float)}[kind]
    if not isinstance(result, types) or (isinstance(result, bool) and kind != "boolean"):
        return [f"{name}: expected {kind}"]
    if "enum" in schema and result not in schema["enum"]:
        return [f"{name}: not an allowed value"]
    return []


FIELD_TYPES = ("date", "amount", "currency", "number", "entity", "text")

_FOREIGN_CURRENCY_PATTERN = re.compile(
    r"(?<![A-Za-z])(?:USD|EUR|GBP|JPY|CNY|AED|SAR|SGD|AUD|CAD|dollars?|euros?|pounds?|yen|dirhams?)(?![A-Za-z])",
    re.IGNORECASE,
)
_MISSING = object()


def _flatten(value: Any, path: str = "") -> dict[str, Any]:
    """Map field paths such as ``items[0].price`` to values. A list of plain values is one field."""
    if isinstance(value, Mapping) and value:
        children = {f"{path}.{key}" if path else str(key): child for key, child in value.items()}
    elif isinstance(value, list) and any(isinstance(item, (Mapping, list)) for item in value):
        children = {f"{path}[{index}]": child for index, child in enumerate(value)}
    else:
        return {path: value} if path else {}
    return {name: leaf for child_path, child in children.items() for name, leaf in _flatten(child, child_path).items()}


def _state(value: Any) -> str:
    if value is _MISSING:
        return "missing"
    if value is None:
        return "null"
    if isinstance(value, str) and not value.strip() or isinstance(value, (list, Mapping)) and not value:
        return "empty"
    return "value"


def _canonical_text(value: Any) -> str:
    """Normalize Unicode, case and spaces, but keep punctuation, which can carry meaning (``-5``)."""
    if isinstance(value, (Mapping, list)):
        value = json.dumps(value, ensure_ascii=False, sort_keys=True)
    return f"TEXT:{' '.join(unicodedata.normalize('NFC', str(value)).casefold().split())}"


def _canonical_date(text: str, language: str | None, date_order: str | None) -> str | None:
    text = normalize_digits(text).strip()
    year = month = day = None
    if match := re.fullmatch(r"([0-9]{4})[-/.]([0-9]{1,2})[-/.]([0-9]{1,2})(?:T[0-9:.]+Z?)?", text):
        year, month, day = map(int, match.groups())
    elif match := re.fullmatch(r"([0-9]{1,2})([-/.])([0-9]{1,2})\2([0-9]{4})", text):
        first, second, year = int(match[1]), int(match[3]), int(match[4])
        if first > 12 or first == second or (date_order == "DMY" and second <= 12):
            day, month = first, second
        elif second > 12 or date_order == "MDY":
            month, day = first, second
        else:
            return None
    else:
        entities = list(extract_numeric_entities(text, language).elements())
        dates = [entity[5:] for entity in entities if entity.startswith("DATE:")]
        others = [entity for entity in entities if not entity.startswith("DATE:")]
        if len(dates) != 1 or len(others) > 1:
            return None
        if not others:
            return f"DATE:{dates[0]}"
        if not re.fullmatch(r"NUM:[0-9]{4}", others[0]):
            return None
        year = int(others[0][4:])
        month, day = map(int, dates[0].split("-"))
    try:
        return f"DATE:{date(year, month, day).isoformat()}"
    except ValueError:
        return None


def _canonical_number(value: Any, field_type: str, language: str | None) -> str | None:
    if isinstance(value, (int, float, Decimal)):
        value = format(Decimal(str(value)), "f")
    if _FOREIGN_CURRENCY_PATTERN.search(value) or any(
        unicodedata.category(character) == "Sc" and character != "₹" for character in value
    ):
        return None
    entities = list(extract_numeric_entities(value, language).elements())
    if len(entities) != 1 or entities[0].startswith("DATE:"):
        return None
    category, _, number = entities[0].partition(":")
    return f"INR:{number}" if field_type == "amount" and category == "NUM" else entities[0]


def _canonical(value: Any, field_type: str, language: str | None, date_order: str | None) -> str:
    canonical = None
    if isinstance(value, bool):
        canonical = f"BOOL:{str(value).lower()}"
    elif field_type == "date" and isinstance(value, str):
        canonical = _canonical_date(value, language, date_order)
    elif field_type in ("amount", "currency", "number") and isinstance(value, (str, int, float, Decimal)):
        canonical = _canonical_number(value, field_type, language)
    elif field_type == "entity" and isinstance(value, str) and (phrase := normalize_text(value)):
        canonical = f"ENTITY:{phrase}"
    return canonical or _canonical_text(value)


def _scores(matches: int, predicted: int, expected: int) -> dict[str, float]:
    precision = matches / predicted if predicted else 0.0
    recall = matches / expected if expected else 0.0
    f1 = 2 * matches / (predicted + expected) if matches else 0.0
    return {"precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4)}


def _confidence(annotations: Any, path: str) -> Any:
    """Return the confidence reported for a field: a number, a list of them, or None."""
    node = annotations
    for key, index in re.findall(r"([^.\[\]]+)|\[([0-9]+)\]", path):
        if index and isinstance(node, list) and int(index) < len(node):
            node = node[int(index)]
        elif key and isinstance(node, Mapping):
            node = node.get(key)
        else:
            return None
    nodes = node if isinstance(node, list) else [node]
    values = [item.get("confidence") if isinstance(item, Mapping) else None for item in nodes]
    values = [value if isinstance(value, (int, float)) and not isinstance(value, bool) else None for value in values]
    if not isinstance(node, list):
        return values[0]
    return values if any(value is not None for value in values) else None


def evaluate_document_extraction(
    expected: Mapping[str, Any],
    extracted: Mapping[str, Any],
    *,
    field_types: Mapping[str, str] | None = None,
    required_fields: Sequence[str] | None = None,
    annotations: Mapping[str, Any] | None = None,
    language: str | None = None,
    date_order: str | None = None,
) -> dict[str, Any]:
    """Score extracted fields against ground truth, field by field and in total.

    ``field_types`` maps paths (``total``, ``items[].price``) to one of:

    - ``date``: a full date in any unambiguous format, or a day and month without a year,
      which never equals a full date. ``03/04/2026`` is read only if ``date_order`` is
      ``DMY`` or ``MDY``.
    - ``amount``: rupees; a value without a currency is taken as rupees.
    - ``currency``: like ``amount``, but a value without a currency does not match one with it.
    - ``number``, ``entity`` (ignores case and punctuation), ``text`` (ignores case and spacing).

    Undeclared numbers are ``number`` and all else is ``text``. A value that cannot be
    normalized is compared as text, so it matches only the same text. Foreign currencies
    are never matched to rupees.

    Rules:

    - A wrong value is both a false positive and a false negative. A field that is missing,
      null or empty instead of a value is a false negative, and a value where none is
      expected is a false positive.
    - If neither side has a value, the same state (null, empty) is correct but adds nothing
      to the totals; different states, such as missing instead of null, are a false negative.
    - A null or empty field absent from the ground truth is ignored.
    - Lists of plain values ignore order. Lists of objects are compared by position, so one
      skipped row shifts every row after it.

    ``extraction_f1`` is computed from the summed counts. ``confidence`` holds the scores
    reported by the API and never affects any other metric.
    """
    field_types = field_types or {}
    if unknown := set(field_types.values()) - set(FIELD_TYPES):
        raise ValueError(f"Unknown field types: {', '.join(sorted(unknown))}")
    if date_order not in (None, "DMY", "MDY"):
        raise ValueError("date_order must be 'DMY', 'MDY' or None.")

    expected_fields, extracted_fields = _flatten(expected), _flatten(extracted)
    totals: Counter[str] = Counter()
    rows = []
    confidence = {}
    for path in expected_fields | extracted_fields:
        values = expected_fields.get(path, _MISSING), extracted_fields.get(path, _MISSING)
        states = tuple(map(_state, values))
        if states[0] == "missing" and states[1] != "value":
            continue
        is_number = isinstance(values[0], (int, float)) and not isinstance(values[0], bool)
        field_type = field_types.get(re.sub(r"\[[0-9]+\]", "[]", path), "number" if is_number else "text")
        items = [
            Counter(
                _canonical(item, field_type, language, date_order)
                for item in (value if isinstance(value, list) else [value])
            )
            if state == "value"
            else Counter()
            for value, state in zip(values, states)
        ]
        matches, expected_count, extracted_count = (items[0] & items[1]).total(), items[0].total(), items[1].total()
        if not expected_count and not extracted_count:
            is_same = states[0] == states[1]
            scores = dict.fromkeys(("precision", "recall", "f1"), float(is_same))
            totals["expected"] += not is_same
        else:
            is_same = items[0] == items[1]
            scores = _scores(matches, extracted_count, expected_count)
            totals.update(matches=matches, expected=expected_count, extracted=extracted_count)
        rows.append(
            {
                "field": path,
                "type": field_type,
                **scores,
                "exact_match": is_same,
                "expected_state": states[0],
                "extracted_state": states[1],
                "expected": ", ".join(sorted(items[0].elements())),
                "extracted": ", ".join(sorted(items[1].elements())),
            }
        )
        if (value := _confidence(annotations, path)) is not None:
            confidence[path] = value

    def accuracy(*types: str) -> float | None:
        outcomes = [row["exact_match"] for row in rows if row["type"] in types]
        return round(sum(outcomes) / len(outcomes), 4) if outcomes else None

    if required_fields is None:
        required_fields = [path for path, value in expected_fields.items() if _state(value) == "value"]
    filled = [path for path, value in extracted_fields.items() if _state(value) == "value"]
    incomplete = [
        name
        for name in required_fields
        if not any(path == name or path.startswith((f"{name}.", f"{name}[")) for path in filled)
    ]
    is_empty = not totals["expected"] and not totals["extracted"]
    overall = (
        dict.fromkeys(("precision", "recall", "f1"), 1.0)
        if is_empty
        else _scores(totals["matches"], totals["extracted"], totals["expected"])
    )
    return {
        **{f"extraction_{name}": value for name, value in overall.items()},
        "extraction_exact_match": all(row["exact_match"] for row in rows),
        "date_accuracy": accuracy("date"),
        "amount_accuracy": accuracy("amount", "currency"),
        "entity_accuracy": accuracy("entity"),
        "required_completeness": (
            round(1 - len(incomplete) / len(required_fields), 4) if required_fields else 1.0
        ),
        "incomplete_required_fields": incomplete,
        "fields": rows,
        "confidence": confidence,
    }
