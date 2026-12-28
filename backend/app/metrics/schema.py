"""Provider-independent record format shared by all evaluation workflows.

This module uses only the standard library, so any tool can load it on its own.
A records file is a JSON array of ``EvaluationRecord`` objects.
"""

from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, fields
import json
from pathlib import Path
from typing import Any


MODES = ("live", "offline_fixture", "imported")


class EvaluationRecordError(ValueError):
    """A record or records file does not follow the schema."""


@dataclass(frozen=True)
class EvaluationRecord:
    """One evaluated input.

    Attributes:
        product: Evaluated product, such as ``mayura``.
        capability: Product capability, such as ``translate`` or ``extract``.
        input_id: Identifier of the evaluated input.
        language: BCP-47 code of the evaluated output, or None if not applicable.
        evaluation_type: What the metrics measure, such as ``numeric_preservation``.
        metrics: JSON object of results. Keys must be strings and numbers finite.
        status: Outcome of the call, such as ``completed`` or ``failed``.
        evidence_path: Evidence file, relative to the records file, or None.
        mode: ``live`` for real API responses, ``offline_fixture`` for synthetic
            ones, ``imported`` for results produced elsewhere.
    """

    product: str
    capability: str
    input_id: str
    language: str | None
    evaluation_type: str
    metrics: dict[str, Any]
    status: str
    evidence_path: str | None
    mode: str

    def __post_init__(self) -> None:
        for name in ("product", "capability", "input_id", "evaluation_type", "status"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise EvaluationRecordError(f"{name} must be a non-empty string")
        for name in ("language", "evidence_path"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise EvaluationRecordError(f"{name} must be a non-empty string or None")
        if self.mode not in MODES:
            raise EvaluationRecordError(f"mode must be one of {', '.join(MODES)}")
        if not isinstance(self.metrics, dict):
            raise EvaluationRecordError("metrics must be a dict")
        try:
            is_plain_json = json.loads(json.dumps(self.metrics, allow_nan=False)) == self.metrics
        except (TypeError, ValueError, RecursionError) as error:
            raise EvaluationRecordError(f"metrics must be JSON serializable: {error}") from None
        if not is_plain_json:
            raise EvaluationRecordError("metrics must use only JSON types with string keys")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "EvaluationRecord":
        """Build a record; missing and unknown fields are errors, never ignored."""
        if not isinstance(data, Mapping):
            raise EvaluationRecordError("a record must be a JSON object")
        names = {field.name for field in fields(cls)}
        if missing := names - data.keys():
            raise EvaluationRecordError(f"missing fields: {', '.join(sorted(missing))}")
        if unknown := data.keys() - names:
            raise EvaluationRecordError(f"unknown fields: {', '.join(sorted(map(str, unknown)))}")
        return cls(**data)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, allow_nan=False)

    @classmethod
    def from_json(cls, text: str) -> "EvaluationRecord":
        try:
            data = json.loads(text)
        except json.JSONDecodeError as error:
            raise EvaluationRecordError(f"invalid JSON: {error}") from None
        return cls.from_dict(data)


def save_records(path: str | Path, records: Iterable[EvaluationRecord]) -> None:
    """Write records to a JSON file, replacing it and creating parent folders."""
    content = json.dumps([record.to_dict() for record in records], ensure_ascii=False, indent=2, allow_nan=False)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content + "\n", encoding="utf-8")


def load_records(path: str | Path) -> list[EvaluationRecord]:
    """Read a records file; one bad record makes the whole file an error."""
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as error:
        raise EvaluationRecordError(f"{path.name}: invalid JSON: {error}") from None
    if not isinstance(data, list):
        raise EvaluationRecordError(f"{path.name}: expected a JSON array of records")
    records = []
    for index, item in enumerate(data):
        try:
            records.append(EvaluationRecord.from_dict(item))
        except EvaluationRecordError as error:
            raise EvaluationRecordError(f"{path.name}: record {index}: {error}") from None
    return records
