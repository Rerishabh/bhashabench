import pytest

from app.metrics.export_sanitizer import (
    SanitizationReport,
    sanitize_export_value,
    validate_draft_content,
)


def _valid_draft(**overrides):
    base = {
        "product": "mayura",
        "capability": "translate",
        "input_id": "draft_hi_001",
        "language": "hi-IN",
        "evaluation_type": "draft_unreviewed",
        "status": "draft",
        "mode": "offline_fixture",
        "prompt_status": "draft",
        "native_reviewer_verified": False,
        "input": "Order 25 December ko deliver hoga and total is ₹1499.",
        "expected_output": "ऑर्डर 25 दिसंबर को डिलीवर होगा और कुल राशि ₹1499 है।",
        "metrics": {},
    }
    return base | overrides


def test_sanitizer_strips_presigned_s3_urls_and_x_amz_params():
    payload = {
        "url": "https://bucket.s3.ap-south-1.amazonaws.com/doc.pdf?X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Credential=ASIA1234567890ABCDEF%2F20261229&X-Amz-Signature=deadbeef",
        "model": "sarvam-latest-tts",
    }
    cleaned, report = sanitize_export_value(payload)
    assert report.sanitized is True
    assert "X-Amz-" not in cleaned["url"]
    assert "ASIA" not in cleaned["url"]
    assert cleaned["url"] == "https://example.invalid/redacted-presigned-url"
    assert cleaned["model"] == "sarvam-latest-tts"


def test_sanitizer_strips_aws_temp_keys_api_keys_headers_and_env_secrets():
    payload = {
        "aws_id": "ASIAABCDEFGHIJKLMNOP",
        "ak": "AKIA1234567890ABCDEF",
        "Authorization": "Bearer secret_token_123456",
        "notes": "key sk_live_abc1234567 and SARVAM_API_KEY=xyz123456",
        "api_key": "should-be-removed",
        "model": "sarvam-latest-tts",
        "legitimate": "आपका ऑर्डर 25 दिसंबर को डिलीवर होगा।",
    }
    cleaned, report = sanitize_export_value(payload)
    assert report.sanitized is True
    assert report.redaction_count >= 5
    assert "api_key" not in cleaned
    assert "Authorization" not in cleaned
    assert "ASIA" not in cleaned["aws_id"]
    assert "AKIA" not in cleaned["ak"]
    assert "sk_live_" not in cleaned["notes"]
    assert "SARVAM_API_KEY=" not in cleaned["notes"]
    assert cleaned["model"] == "sarvam-latest-tts"
    assert cleaned["legitimate"] == "आपका ऑर्डर 25 दिसंबर को डिलीवर होगा।"


def test_sanitizer_leaves_clean_content_untouched():
    payload = {"model": "sarvam-latest-tts", "text": "25 December ₹1499"}
    cleaned, report = sanitize_export_value(payload)
    assert cleaned == payload
    assert report == SanitizationReport(sanitized=False, redaction_count=0, reasons=[])


def test_validate_draft_content_accepts_valid_draft():
    assert validate_draft_content(_valid_draft()) == []


@pytest.mark.parametrize(
    "overrides, expected_fragment",
    [
        ({"language": ""}, "language must be a non-empty string"),
        ({"language": "xx-XX"}, "not in supported languages"),
        ({"capability": " "}, "capability must be a non-empty string"),
        ({"mode": "live"}, "cannot claim mode 'live'"),
        ({"mode": "unknown"}, "mode must be one of"),
        ({"prompt_status": "verified"}, "prompt_status='draft'"),
        ({"native_reviewer_verified": True}, "native_reviewer_verified=false"),
        ({"expected_output": ""}, "expected_output is required"),
        ({"metrics": {"numeric_f1": 1.0}}, "must not invent evaluation metrics"),
    ],
)
def test_validate_draft_content_rejects_invalid_cases(overrides, expected_fragment):
    errors = validate_draft_content(_valid_draft(**overrides))
    assert any(expected_fragment in err for err in errors)
