"""FastAPI endpoints for health checks and deterministic pair evaluation."""

from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field, StrictStr

from .metrics.evaluator import evaluate_pair


MAX_TEXT_LENGTH = 10_000


class EvaluationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reference: StrictStr = Field(max_length=MAX_TEXT_LENGTH)
    hypothesis: StrictStr = Field(max_length=MAX_TEXT_LENGTH)
    expected_entities: list[StrictStr] | None = None
    predicted_entities: list[StrictStr] | None = None


class EvaluateResponse(BaseModel):
    wer: float
    cer: float
    numeric_accuracy: float
    entity_accuracy: float | None
    code_switch_accuracy: float


app = FastAPI(title="BhashaBench", version="0.1.0")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "project": "BhashaBench"}


@app.post("/api/evaluate")
def evaluate(request: EvaluationRequest) -> EvaluateResponse:
    return EvaluateResponse(
        **evaluate_pair(
            reference=request.reference,
            hypothesis=request.hypothesis,
            expected_entities=request.expected_entities,
            predicted_entities=request.predicted_entities,
        )
    )