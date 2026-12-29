"""Export sanitization and draft-provenance helpers for BhashaBench."""

from dataclasses import dataclass, field
import re
from typing import Any

from app.metrics.schema import MODES, EvaluationRecord, EvaluationRecordError

SUPPORTED_LANGUAGES = frozenset(
    {
        "hi-IN",
        "bn-IN",
        "ta-IN",
        "te-IN",
        "mr-IN",
        "gu-IN",
        "kn-IN",
        "ml-IN",
        "pa-IN",
        "od-IN",
        "en-IN",
    }
)

PRIVATE_KEY_NAMES = (
    "api_key",
    "api_subscription_key",
    "authorization",
    "x-api-key",
    "secret",
    "token",
    "signed_url",
    "presigned_url",
    "endpoint_url",
    "aws_access_key_id",
    "aws_secret_access_key",
    "aws_session_token",
)

# Publicly documented neutral alias that must be preserved.
PUBLIC_MODEL_ALIASES = frozenset({"sarvam-latest-tts", "bulbul:v3", "bulbul:v4-flash", "mayura:v1", "sarvam-105b", "sarvam-prism"})

_PRESIGNED_URL_RE = re.compile(
    r"https?://[^\s\"']*(?:X-Amz-(?:Algorithm|Credential|Signature|Security-Token|Date|Expires|SignedHeaders)|AWSAccessKeyId=)[^\s\"']*",
    re.IGNORECASE,
)
_SIGNED_TOKEN_URL_RE = re.compile(r"https?://[^\s\"']*\?[^\s\"']*(?:token|sig|signature)=[^\s\"']+", re.IGNORECASE)
_WS_URL_RE = re.compile(r"wss?://[^\s\"']+", re.IGNORECASE)
_AWS_TEMP_KEY_RE = re.compile(r"\b(?:ASIA|AKIA)[0-9A-Z]{16}\b")
_API_KEY_VALUE_RE = re.compile(r"\bsk_[A-Za-z0-9_-]{8,}\b")
_BEARER_RE = re.compile(r"\bBearer\s+[A-Za-z0-9._\-+/=]{8,}", re.IGNORECASE)
_ENV_SECRET_RE = re.compile(
    r"\b(?:SARVAM_API_KEY|SARVAM_VOICE_AGENT_API_KEY|AWS_SECRET_ACCESS_KEY|AWS_SESSION_TOKEN)\s*=\s*[^\s\"']+",
    re.IGNORECASE,
)
_LOCAL_USER_PATH_RE = re.compile(r"[A-Za-z]:\\Users\\[^\s\"']+|/Users/[^\s\"']+|/home/[^\s\"']+")


@dataclass
class SanitizationReport:
    sanitized: bool = False
    redaction_count: int = 0
    reasons: list[str] = field(default_factory=list)

    def record(self, reason: str, count: int = 1) -> None:
        self.sanitized = True
        self.redaction_count += count
        if reason not in self.reasons:
            self.reasons.append(reason)


def sanitize_export_value(value: Any, report: SanitizationReport | None = None) -> tuple[Any, SanitizationReport]:
    """Recursively strip presigned URLs, credentials, tokens, and secret-bearing fields."""
    rep = report if report is not None else SanitizationReport()

    if isinstance(value, dict):
        cleaned: dict[str, Any] = {}
        for k, v in value.items():
            key_lower = str(k).lower()
            if any(pk in key_lower for pk in PRIVATE_KEY_NAMES):
                rep.record(f"removed_key:{k}")
                continue
            sub_val, _ = sanitize_export_value(v, rep)
            cleaned[k] = sub_val
        return cleaned, rep

    if isinstance(value, list):
        return [sanitize_export_value(item, rep)[0] for item in value], rep

    if isinstance(value, str):
        out = value
        if _PRESIGNED_URL_RE.search(out):
            out = _PRESIGNED_URL_RE.sub("https://example.invalid/redacted-presigned-url", out)
            rep.record("presigned_url")
        if _SIGNED_TOKEN_URL_RE.search(out):
            out = _SIGNED_TOKEN_URL_RE.sub("https://example.invalid/redacted-url", out)
            rep.record("signed_url")
        if _WS_URL_RE.search(out):
            out = _WS_URL_RE.sub("[redacted-ws-url]", out)
            rep.record("ws_url")
        if _AWS_TEMP_KEY_RE.search(out):
            out = _AWS_TEMP_KEY_RE.sub("[redacted-aws-key]", out)
            rep.record("aws_access_key")
        if _API_KEY_VALUE_RE.search(out):
            out = _API_KEY_VALUE_RE.sub("[redacted-api-key]", out)
            rep.record("api_key")
        if _BEARER_RE.search(out):
            out = _BEARER_RE.sub("Bearer [redacted-token]", out)
            rep.record("bearer_token")
        if _ENV_SECRET_RE.search(out):
            out = _ENV_SECRET_RE.sub("[redacted-env-secret]", out)
            rep.record("env_secret")
        if _LOCAL_USER_PATH_RE.search(out):
            out = _LOCAL_USER_PATH_RE.sub("[local-path]", out)
            rep.record("local_path")
        return out, rep

    return value, rep


def validate_draft_content(payload: Any) -> list[str]:
    """Validate draft evaluation content against BhashaBench schema and draft provenance rules."""
    errors: list[str] = []
    if not isinstance(payload, dict):
        return ["Content must be a JSON object."]

    for required in ("product", "capability", "input_id", "language", "evaluation_type", "status", "mode"):
        val = payload.get(required)
        if not isinstance(val, str) or not val.strip():
            errors.append(f"{required} must be a non-empty string.")

    lang = payload.get("language")
    if isinstance(lang, str) and lang.strip() and lang.strip() not in SUPPORTED_LANGUAGES:
        errors.append(f"language '{lang}' is not in supported languages: {', '.join(sorted(SUPPORTED_LANGUAGES))}.")

    mode = payload.get("mode")
    if isinstance(mode, str) and mode.strip() not in MODES:
        errors.append(f"mode must be one of {', '.join(MODES)}.")
    elif mode == "live":
        errors.append("Draft content cannot claim mode 'live'.")

    if payload.get("prompt_status") != "draft" or payload.get("native_reviewer_verified") is not False:
        errors.append("Drafts must explicitly set prompt_status='draft' and native_reviewer_verified=false.")

    expected = payload.get("expected_output")
    capability = str(payload.get("capability") or "").strip().lower()
    if capability in ("translate", "field_extraction", "transcribe", "numeric_preservation"):
        if not isinstance(expected, str) or not expected.strip():
            errors.append(f"expected_output is required for capability '{capability}'.")

    if "input" not in payload or not isinstance(payload.get("input"), str) or not payload["input"].strip():
        errors.append("input must be a non-empty string.")

    metrics = payload.get("metrics", {})
    if not isinstance(metrics, dict) or metrics:
        errors.append("Drafts must not invent evaluation metrics (metrics must be {}).")

    if not errors:
        try:
            EvaluationRecord(
                product=payload["product"],
                capability=payload["capability"],
                input_id=payload["input_id"],
                language=payload["language"],
                evaluation_type=payload["evaluation_type"],
                metrics=metrics,
                status=payload["status"],
                evidence_path=None,
                mode=payload["mode"],
            )
        except EvaluationRecordError as exc:
            errors.append(str(exc))

    return errors
