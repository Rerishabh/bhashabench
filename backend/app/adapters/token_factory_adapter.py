"""Token Factory chat adapter: run one prompt on several models and check the answers.

Contract: ``client.chat.completions_v2`` and ``client.chat_completion.list_models_v2``.
``MODELS`` holds the IDs named by ``sarvamai`` 0.1.52. An ID in that list may still be
unavailable to an account, so check ``list_models`` at run time.
"""

from collections.abc import Collection, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass
import time
from typing import Any

from app.metrics.evaluator import evaluate_pair
from app.metrics.schema import EvaluationRecord
from app.phase1_workflow import Evaluation

from .base import ProviderError
from .sarvam_common import (
    call_error,
    error_request_id,
    has_response,
    invalid_request,
    request_options,
    resolve_client,
    to_plain,
)
from .sarvam_stt import elapsed_ms, optional_str, provider_error


MODELS = (
    "sarvam-105b",
    "sarvam-105b-conversations",
    "glm5.3",
    "glm5.3-flash",
    "gemma4",
    "deepseekv4.1-flash-1017",
    "deepseekv4.1-flash-1017-interactive",
    "deepseekv4.1-flash-1214",
    "deepseekv4-pro",
    "kimi-k3.1-pro",
    "qwen38-27b",
)


@dataclass(frozen=True)
class ModelList:
    """Outcome of one model listing. ``models`` is None on failure."""

    models: tuple[str, ...] | None
    latency_ms: float
    error: ProviderError | None


@dataclass(frozen=True)
class CompletionResult:
    """Outcome of one prompt on one model.

    ``text`` is None on failure. In ``metadata``, ``request_id`` is the completion ID, the
    only identifier in a successful response, and ``usage`` is None if it was not returned.
    """

    prompt: str
    model: str
    text: str | None
    latency_ms: float
    metadata: Mapping[str, Any]
    error: ProviderError | None
    execution_mode: str


def _model_unavailable(status_code: int | None = None) -> ProviderError:
    return ProviderError("model_unavailable", status_code, "The model is not available to this account.", False)


class TokenFactoryAdapter:
    """Call Token Factory chat models; failures are returned, not raised.

    ``max_tokens`` includes reasoning tokens, so a low value can leave no visible answer.
    Answers can differ between calls even with ``temperature`` 0 and a ``seed``.
    ``timeout_s`` limits each connect, read and write separately, not the whole call.
    """

    def __init__(
        self,
        temperature: float | None = 0.0,
        max_tokens: int | None = 2048,
        seed: int | None = None,
        response_format: Mapping[str, Any] | None = None,
        max_retries: int = 0,
        timeout_s: float = 120.0,
        client: Any | None = None,
        execution_mode: str | None = None,
    ) -> None:
        self.options = {
            "temperature": temperature,
            "max_tokens": max_tokens,
            "seed": seed,
            "response_format": response_format,
        }
        self.max_retries = max_retries
        self.timeout_s = timeout_s
        self.client, self.execution_mode = resolve_client(client, execution_mode)

    def list_models(self) -> ModelList:
        """Return the model IDs that the API lists now."""
        started = time.perf_counter()
        try:
            response = self.client.chat_completion.list_models_v2(
                request_options=request_options(self.max_retries, self.timeout_s)
            )
        except Exception as exception:
            return ModelList(None, elapsed_ms(started), call_error(exception))
        latency_ms = elapsed_ms(started)
        items = (to_plain(response) or {}).get("data")
        models = [item.get("id") if isinstance(item, Mapping) else None for item in items or ()]
        if not isinstance(items, list) or not all(isinstance(model, str) for model in models):
            return ModelList(None, latency_ms, provider_error("invalid_response"))
        return ModelList(tuple(models), latency_ms, None)

    def complete(self, prompt: str, model: str) -> CompletionResult:
        """Send ``prompt`` as one user message to ``model``."""
        metadata: dict[str, Any] = {
            "request_id": None,
            "model": model,
            "response_model": None,
            "finish_reason": None,
            "usage": None,
            **self.options,
        }

        def result(latency_ms: float, text: str | None = None, error: ProviderError | None = None) -> CompletionResult:
            return CompletionResult(prompt, model, text, latency_ms, metadata, error, self.execution_mode)

        if not isinstance(prompt, str) or not prompt.strip():
            return result(0.0, error=invalid_request("The prompt must not be empty."))
        if not isinstance(model, str) or not model.strip():
            return result(0.0, error=invalid_request("The model ID must not be empty."))

        started = time.perf_counter()
        try:
            response = self.client.chat.completions_v2(
                messages=[{"role": "user", "content": prompt}],
                model=model,
                request_options=request_options(self.max_retries, self.timeout_s),
                **{name: value for name, value in self.options.items() if value is not None},
            )
        except Exception as exception:
            metadata["request_id"] = error_request_id(exception)
            error = call_error(exception)
            return result(elapsed_ms(started), error=_model_unavailable(404) if error.status_code == 404 else error)
        latency_ms = elapsed_ms(started)

        data = to_plain(response) or {}
        choices = data.get("choices")
        choice = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], Mapping) else {}
        message = choice.get("message")
        text = message.get("content") if isinstance(message, Mapping) else None
        metadata["request_id"] = optional_str(data.get("id"))
        metadata["response_model"] = optional_str(data.get("model"))
        metadata["finish_reason"] = optional_str(choice.get("finish_reason"))
        metadata["usage"] = data["usage"] if isinstance(data.get("usage"), Mapping) else None
        if isinstance(text, str) and text.strip():
            return result(latency_ms, text)
        if metadata["finish_reason"] == "length":
            message = "The model reached max_tokens before it wrote an answer."
            return result(latency_ms, error=ProviderError("invalid_response", None, message, False))
        return result(latency_ms, error=provider_error("invalid_response"))

    def compare(
        self, prompt: str, models: Sequence[str], available: Collection[str] | None = None
    ) -> Iterator[CompletionResult]:
        """Run ``prompt`` on each model in turn, yielding each result as soon as it is ready.

        With ``available`` (from ``list_models``), other models are reported as
        ``model_unavailable`` without a request. One failure does not stop the rest.
        """
        for model in models:
            if available is None or model in available:
                yield self.complete(prompt, model)
            else:
                yield CompletionResult(
                    prompt, model, None, 0.0, {"model": model}, _model_unavailable(), self.execution_mode
                )


def evaluate_completion(
    input_id: str, result: CompletionResult, *, language: str, reference: str | None = None
) -> Evaluation | None:
    """Turn a completion into a record, or None for a live call that Sarvam never answered.

    ``reference`` is a text with the dates, amounts and numbers that the answer must keep.
    Only those are compared; the scores say nothing about the rest of the answer. Without a
    ``reference`` there are no scores.
    """
    if result.execution_mode == "live" and not has_response(result.error):
        return None
    metadata = result.metadata
    metrics: dict[str, Any] = {
        "model": result.model,
        "latency_ms": result.latency_ms,
        "request_id": metadata.get("request_id"),
        "finish_reason": metadata.get("finish_reason"),
        "usage": metadata.get("usage"),
        "error_kind": result.error.kind if result.error else None,
    }
    checks: dict[str, bool] = {}
    if result.error is None and reference is not None:
        scores = evaluate_pair(reference, result.text, language=language)
        metrics |= {name: value for name, value in scores.items() if name.startswith("numeric_")}
        checks["numeric_exact_match"] = scores["numeric_exact_match"]
    record = EvaluationRecord(
        product="token_factory",
        capability="chat",
        input_id=input_id,
        language=language,
        evaluation_type="numeric_preservation" if reference is not None else "completion",
        metrics=metrics,
        status="failed" if result.error else "completed",
        evidence_path=None,
        mode=result.execution_mode,
    )
    evidence = {
        "prompt": result.prompt,
        "reference": reference,
        "text": result.text,
        "metadata": dict(metadata),
        "latency_ms": result.latency_ms,
        "error": asdict(result.error) if result.error else None,
    }
    return Evaluation(record, evidence, checks)
