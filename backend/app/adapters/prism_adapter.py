"""Sarvam Prism decision adapter and probability-based routing.

Contract: ``client.decisions.create`` (``POST /v2/systemone``) with ``sarvam-prism``. The
response has no request ID.

Prism is a second opinion beside the deterministic metrics and never replaces them. Its
probabilities are model outputs, not guaranteed chances of being right: check them, and
any routing thresholds, against labelled examples with ``evaluate_routing``.

``auto_pass``, ``human_review`` and ``fail`` are BhashaBench routes, not Prism categories.
"""

from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
import json
import math
import time
from typing import Any

from .base import ProviderError
from .sarvam_common import call_error, invalid_request, request_options, resolve_client, to_plain
from .sarvam_stt import elapsed_ms, provider_error


MODEL = "sarvam-prism"
ROUTES = ("auto_pass", "human_review", "fail")
_QUESTION_KEYS = {"type", "instructions", "criteria"}


def question_problem(question: Any) -> str | None:
    """Return why a question breaks the documented Prism rules, or None."""
    if not isinstance(question, Mapping):
        return "A question must be an object."
    if set(question) - _QUESTION_KEYS:
        return "A question may only have type, instructions and criteria."
    kind, criteria, instructions = (question.get(key) for key in ("type", "criteria", "instructions"))
    if instructions is not None and not isinstance(instructions, (str, Mapping, list)):
        return "Instructions must be text, an object or an array."
    if kind == "noul":
        if criteria is not None and (
            not isinstance(criteria, Mapping)
            or set(criteria) - {"true", "false"}
            or not all(isinstance(text, str) for text in criteria.values())
        ):
            return "Criteria of a noul question may only describe 'true' and 'false'."
        return None if instructions or criteria else "A noul question needs instructions or criteria."
    if kind == "choice":
        if not isinstance(criteria, Mapping) or not 2 <= len(criteria) <= 255:
            return "A choice question needs 2 to 255 options."
        if not all(isinstance(key, str) and (text is None or isinstance(text, str)) for key, text in criteria.items()):
            return "Choice options must map text IDs to descriptions."
        return None
    if kind == "score":
        if not isinstance(criteria, list) or not 2 <= len(criteria) <= 10:
            return "A score question needs 2 to 10 levels."
        return None if all(isinstance(level, str) for level in criteria) else "Score levels must be text."
    return "The question type must be noul, choice or score."


def _is_probability(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and 0 <= value <= 1


def _is_valid_answer(question: Mapping[str, Any], answer: Any) -> bool:
    """Check an answer against the contract; nothing is repaired or filled in."""
    if not isinstance(answer, Mapping) or answer.get("type") != question["type"]:
        return False
    if question["type"] == "noul":
        return _is_probability(answer.get("noul"))
    is_choice = question["type"] == "choice"
    options = set(question["criteria"]) if is_choice else set(map(str, range(len(question["criteria"]))))
    probabilities = answer.get("probabilities")
    if (
        not isinstance(probabilities, Mapping)
        or set(probabilities) != options
        or not all(map(_is_probability, probabilities.values()))
        # Probabilities arrive rounded, so many options can add up to slightly more or less than 1.
        or abs(math.fsum(probabilities.values()) - 1) > max(0.01, len(options) * 0.0001)
        or not _is_probability(answer.get("confidence"))
    ):
        return False
    if is_choice:
        choice = answer.get("choice")
        return choice in options and probabilities[choice] >= max(probabilities.values()) - 0.001
    score = answer.get("score")
    return isinstance(score, (int, float)) and not isinstance(score, bool) and 0 <= score <= len(options) - 1


@dataclass(frozen=True)
class DecisionResult:
    """Outcome of one Prism call.

    ``answers`` maps question IDs to answers exactly as returned, with every probability,
    or is None on failure. ``raw`` is the whole response, kept even if it was unusable.
    """

    answers: Mapping[str, Mapping[str, Any]] | None
    latency_ms: float
    metadata: Mapping[str, Any]
    raw: Mapping[str, Any] | None
    error: ProviderError | None
    execution_mode: str


class PrismAdapter:
    """Ask Prism typed questions; failures are returned, not raised.

    Token limits are left to the server, which rejects the request rather than cutting it.
    """

    def __init__(
        self,
        max_retries: int = 0,
        timeout_s: float = 60.0,
        client: Any | None = None,
        execution_mode: str | None = None,
    ) -> None:
        self.options = request_options(max_retries, timeout_s)
        self.client, self.execution_mode = resolve_client(client, execution_mode)

    def decide(
        self, state: str | Mapping[str, Any] | Sequence[Any], questions: Mapping[str, Mapping[str, Any]]
    ) -> DecisionResult:
        """Answer all questions about ``state``. One unusable answer fails the whole call."""
        metadata = {"model": MODEL, "input_tokens": None}

        def result(
            latency_ms: float,
            answers: Mapping[str, Any] | None = None,
            raw: Mapping[str, Any] | None = None,
            error: ProviderError | None = None,
        ) -> DecisionResult:
            return DecisionResult(answers, latency_ms, metadata, raw, error, self.execution_mode)

        if problem := self._input_problem(state, questions):
            return result(0.0, error=invalid_request(problem))

        started = time.perf_counter()
        try:
            response = self.client.decisions.create(
                model=MODEL, state=state, questions=questions, request_options=self.options
            )
        except Exception as exception:
            return result(elapsed_ms(started), error=call_error(exception))
        latency_ms = elapsed_ms(started)

        raw = to_plain(response) or {}
        usage = raw.get("usage")
        metadata["input_tokens"] = usage.get("input_tokens") if isinstance(usage, Mapping) else None
        answers = raw.get("answers")
        if (
            not isinstance(answers, Mapping)
            or set(answers) != set(questions)
            or not all(_is_valid_answer(question, answers[name]) for name, question in questions.items())
        ):
            return result(latency_ms, raw=raw, error=provider_error("invalid_response"))
        return result(latency_ms, answers=answers, raw=raw)

    @staticmethod
    def _input_problem(state: Any, questions: Any) -> str | None:
        if not isinstance(state, (str, Mapping, list)):
            return "The state must be text, an object or an array."
        if not isinstance(questions, Mapping) or not questions:
            return "At least one question is needed."
        for name, question in questions.items():
            if problem := question_problem(question):
                return f"Question {name}: {problem}"
        try:
            json.dumps([state, questions], allow_nan=False)
        except (TypeError, ValueError):
            return "The state and questions must be JSON serializable."
        return None


@dataclass(frozen=True)
class RoutingPolicy:
    """Thresholds on the probability that a record is acceptable.

    At or above ``pass_at`` it is ``auto_pass``, at or below ``fail_at`` it is ``fail``, and
    anything between is ``human_review``.
    """

    pass_at: float
    fail_at: float

    def __post_init__(self) -> None:
        if not 0 <= self.fail_at < self.pass_at <= 1:
            raise ValueError("Thresholds must satisfy 0 <= fail_at < pass_at <= 1.")


# A cautious starting point that has not been calibrated on labelled data.
UNCALIBRATED_POLICY = RoutingPolicy(pass_at=0.9, fail_at=0.1)


@dataclass(frozen=True)
class EvaluationQuestion:
    """A Prism question and the answers that mean the record is acceptable.

    ``acceptable`` holds ``yes`` or ``no`` for noul, option IDs for choice, and level
    indexes (``"0"`` is the lowest) for score.
    """

    question: Mapping[str, Any]
    acceptable: frozenset[str]

    def __post_init__(self) -> None:
        if problem := question_problem(self.question):
            raise ValueError(problem)
        kind, criteria = self.question["type"], self.question.get("criteria")
        options = {"yes", "no"} if kind == "noul" else set(criteria) if kind == "choice" else set(
            map(str, range(len(criteria)))
        )
        if not self.acceptable or not self.acceptable < options:
            raise ValueError("acceptable must name some, but not all, possible answers.")


def _noul(instructions: str, acceptable: str) -> EvaluationQuestion:
    return EvaluationQuestion({"type": "noul", "instructions": instructions}, frozenset({acceptable}))


QUESTIONS: Mapping[str, EvaluationQuestion] = {
    "intent_preserved": _noul("Does the translation preserve the original intent of the source text?", "yes"),
    "amount_preserved": _noul("Is every monetary amount in the source preserved in the output?", "yes"),
    "date_preserved": _noul("Is every date in the source preserved in the output?", "yes"),
    "invoice_total_agrees": _noul("Does the extracted invoice total agree with the ground truth?", "yes"),
    "needs_human_review": _noul("Should this record be escalated for human review?", "no"),
    "main_problem": EvaluationQuestion(
        {
            "type": "choice",
            "instructions": "What is the main problem with the output, compared with the source or ground truth?",
            "criteria": {
                "none": "No meaningful problem",
                "number_or_date": "A number, amount or date is wrong or missing",
                "name": "A person, place or organization is wrong or missing",
                "meaning": "The meaning is changed",
                "other": "Another problem",
            },
        },
        frozenset({"none"}),
    ),
    "severity": EvaluationQuestion(
        {
            "type": "score",
            "instructions": "How severe are the errors in the output?",
            "criteria": ["no errors", "cosmetic", "minor", "major", "critical"],
        },
        frozenset({"0", "1"}),
    ),
}


def acceptable_probability(item: EvaluationQuestion, answer: Mapping[str, Any] | None) -> float | None:
    """Return the probability given to the acceptable answers, or None without a usable answer."""
    if answer is None or not _is_valid_answer(item.question, answer):
        return None
    if item.question["type"] == "noul":
        probability = answer["noul"] if "yes" in item.acceptable else 1 - answer["noul"]
    else:
        probability = math.fsum(answer["probabilities"][name] for name in item.acceptable)
    # Rounding removes binary noise such as 1 - 0.1 - 0.8, which could cross a threshold.
    return min(1.0, round(probability, 6))


def route(probability: float | None, policy: RoutingPolicy, checks: Collection[bool] = ()) -> str:
    """Choose a route. Without a probability, or if a deterministic check failed, nothing passes automatically."""
    if probability is None:
        return "human_review"
    if not _is_probability(probability):
        raise ValueError("probability must be between 0 and 1.")
    if probability <= policy.fail_at:
        return "fail"
    return "auto_pass" if probability >= policy.pass_at and all(checks) else "human_review"


def evaluate_routing(examples: Iterable[tuple[float, bool]], policy: RoutingPolicy) -> dict[str, Any]:
    """Measure a policy on ``(acceptable probability, is really acceptable)`` examples.

    ``brier_score`` is the mean squared error of the probabilities: 0 is best, and always
    answering 0.5 gives 0.25.
    """
    examples = list(examples)
    if not examples:
        raise ValueError("At least one labelled example is needed.")
    routes = [(route(probability, policy), label) for probability, label in examples]
    return {
        "examples": len(examples),
        **{name: sum(chosen == name for chosen, _ in routes) for name in ROUTES},
        "wrongly_passed": sum(chosen == "auto_pass" and not label for chosen, label in routes),
        "wrongly_failed": sum(chosen == "fail" and label for chosen, label in routes),
        "brier_score": round(math.fsum((p - label) ** 2 for p, label in examples) / len(examples), 4),
    }
