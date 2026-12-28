"""Helpers shared by the Mayura, Document AI, Prism, Token Factory and Dictate adapters."""

from collections.abc import Mapping
import re
from typing import Any

from pydantic import ValidationError
from sarvamai.core.api_error import ApiError

from .base import ProviderError
from .sarvam_stt import build_client, classify_exception, provider_error


_REQUEST_ID_PATTERN = re.compile(r"[A-Za-z0-9_\-]{1,100}")


def resolve_client(client: Any | None, execution_mode: str | None) -> tuple[Any, str]:
    """Return the client and how its results must be labelled.

    An injected client counts as ``offline_fixture`` unless the caller states that it
    is a real one, so synthetic responses are not labelled live by accident.
    """
    if execution_mode not in (None, "live", "offline_fixture"):
        raise ValueError("execution_mode must be 'live' or 'offline_fixture'.")
    if client is not None:
        return client, execution_mode or "offline_fixture"
    if execution_mode == "offline_fixture":
        raise ValueError("offline_fixture mode needs an injected client.")
    return build_client(), "live"


def request_options(max_retries: int, timeout_s: float) -> dict[str, Any]:
    return {"max_retries": max_retries, "timeout_in_seconds": timeout_s}


def invalid_request(message: str) -> ProviderError:
    """Describe input rejected locally, before any request."""
    return ProviderError(kind="invalid_request", status_code=None, message=message, retryable=False)


def call_error(exception: Exception) -> ProviderError:
    """Classify an SDK exception; a 2xx response the SDK cannot read is ``invalid_response``."""
    if isinstance(exception, ValidationError):
        return provider_error("invalid_response")
    if isinstance(exception, ApiError) and exception.status_code is not None and 200 <= exception.status_code < 300:
        return provider_error("invalid_response", exception.status_code)
    return classify_exception(exception)


def has_response(error: ProviderError | None) -> bool:
    """Whether Sarvam answered the request. Local rejections and lost connections have no answer."""
    return error is None or error.status_code is not None or error.kind == "invalid_response"


def error_request_id(exception: Exception) -> str | None:
    """Return the request ID of an error response, which support needs to trace it."""
    body = getattr(exception, "body", None)
    error = body.get("error") if isinstance(body, Mapping) else None
    request_id = error.get("request_id") if isinstance(error, Mapping) else None
    is_safe = isinstance(request_id, str) and _REQUEST_ID_PATTERN.fullmatch(request_id)
    return request_id if is_safe else None


def to_plain(response: Any) -> dict[str, Any] | None:
    """Convert an SDK model or mapping to plain data, or None if it is neither."""
    if isinstance(response, Mapping):
        return dict(response)
    if hasattr(response, "model_dump"):
        return response.model_dump(mode="json")
    return None
