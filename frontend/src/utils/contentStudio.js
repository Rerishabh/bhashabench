export const SUPPORTED_LANGUAGES = [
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
];

export const VALID_MODES = ["live", "offline_fixture", "imported"];

export const SUPPORTED_PRODUCTS = [
  "mayura",
  "document_ai",
  "prism",
  "token_factory",
  "dictate",
  "saaras",
  "voice_agents",
  "bulbul:v3",
  "bulbul:v4-flash",
  "sarvam-latest-tts",
];

export const SUPPORTED_CAPABILITIES = [
  "translate",
  "transcribe",
  "field_extraction",
  "numeric_preservation",
  "synthesize",
  "evaluate",
];

const PRIVATE_KEY_NAMES = [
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
];

const PRESIGNED_URL_RE =
  /https?:\/\/[^\s"']*(?:X-Amz-(?:Algorithm|Credential|Signature|Security-Token|Date|Expires|SignedHeaders)|AWSAccessKeyId=)[^\s"']*/gi;
const SIGNED_TOKEN_URL_RE = /https?:\/\/[^\s"']*\?[^\s"']*(?:token|sig|signature)=[^\s"']+/gi;
const WS_URL_RE = /wss?:\/\/[^\s"']+/gi;
const AWS_TEMP_KEY_RE = /\b(?:ASIA|AKIA)[0-9A-Z]{16}\b/g;
const API_KEY_VALUE_RE = /\bsk_[A-Za-z0-9_-]{8,}\b/g;
const BEARER_RE = /\bBearer\s+[A-Za-z0-9._\-+/=]{8,}/gi;
const ENV_SECRET_RE =
  /\b(?:SARVAM_API_KEY|SARVAM_VOICE_AGENT_API_KEY|AWS_SECRET_ACCESS_KEY|AWS_SESSION_TOKEN)\s*=\s*[^\s"']+/gi;
const LOCAL_USER_PATH_RE = /[A-Za-z]:\\Users\\[^\s"']+|\/Users\/[^\s"']+|\/home\/[^\s"']+/g;

export function sanitizeExportData(value) {
  const reasons = new Set();
  let redactionCount = 0;

  const record = (reason) => {
    redactionCount += 1;
    reasons.add(reason);
  };

  const walk = (node) => {
    if (Array.isArray(node)) {
      return node.map(walk);
    }
    if (node && typeof node === "object") {
      const out = {};
      for (const [k, v] of Object.entries(node)) {
        const lower = k.toLowerCase();
        if (PRIVATE_KEY_NAMES.some((pk) => lower.includes(pk))) {
          record(`removed_key:${k}`);
          continue;
        }
        out[k] = walk(v);
      }
      return out;
    }
    if (typeof node === "string") {
      let s = node;
      if (PRESIGNED_URL_RE.test(s)) {
        PRESIGNED_URL_RE.lastIndex = 0;
        s = s.replace(PRESIGNED_URL_RE, "https://example.invalid/redacted-presigned-url");
        record("presigned_url");
      }
      if (SIGNED_TOKEN_URL_RE.test(s)) {
        SIGNED_TOKEN_URL_RE.lastIndex = 0;
        s = s.replace(SIGNED_TOKEN_URL_RE, "https://example.invalid/redacted-url");
        record("signed_url");
      }
      if (WS_URL_RE.test(s)) {
        WS_URL_RE.lastIndex = 0;
        s = s.replace(WS_URL_RE, "[redacted-ws-url]");
        record("ws_url");
      }
      if (AWS_TEMP_KEY_RE.test(s)) {
        AWS_TEMP_KEY_RE.lastIndex = 0;
        s = s.replace(AWS_TEMP_KEY_RE, "[redacted-aws-key]");
        record("aws_access_key");
      }
      if (API_KEY_VALUE_RE.test(s)) {
        API_KEY_VALUE_RE.lastIndex = 0;
        s = s.replace(API_KEY_VALUE_RE, "[redacted-api-key]");
        record("api_key");
      }
      if (BEARER_RE.test(s)) {
        BEARER_RE.lastIndex = 0;
        s = s.replace(BEARER_RE, "Bearer [redacted-token]");
        record("bearer_token");
      }
      if (ENV_SECRET_RE.test(s)) {
        ENV_SECRET_RE.lastIndex = 0;
        s = s.replace(ENV_SECRET_RE, "[redacted-env-secret]");
        record("env_secret");
      }
      if (LOCAL_USER_PATH_RE.test(s)) {
        LOCAL_USER_PATH_RE.lastIndex = 0;
        s = s.replace(LOCAL_USER_PATH_RE, "[local-path]");
        record("local_path");
      }
      return s;
    }
    return node;
  };

  const data = walk(value);
  return {
    data,
    sanitized: redactionCount > 0,
    redactionCount,
    reasons: Array.from(reasons),
  };
}

export function validateJsonText(rawText) {
  try {
    const parsed = JSON.parse(rawText);
    return { ok: true, value: parsed };
  } catch (err) {
    return { ok: false, error: err instanceof Error ? err.message : "Invalid JSON" };
  }
}

export function validateDraftRecord(payload) {
  const errors = [];
  if (!payload || typeof payload !== "object" || Array.isArray(payload)) {
    return ["Content must be a JSON object."];
  }

  for (const field of ["product", "capability", "input_id", "language", "evaluation_type", "status", "mode"]) {
    const val = payload[field];
    if (typeof val !== "string" || !val.trim()) {
      errors.push(`${field} must be a non-empty string.`);
    }
  }

  if (typeof payload.language === "string" && payload.language.trim() && !SUPPORTED_LANGUAGES.includes(payload.language.trim())) {
    errors.push(`language '${payload.language}' is not supported.`);
  }

  if (typeof payload.mode === "string" && payload.mode.trim()) {
    if (!VALID_MODES.includes(payload.mode.trim())) {
      errors.push(`mode must be one of: ${VALID_MODES.join(", ")}.`);
    } else if (payload.mode.trim() === "live") {
      errors.push("Draft content cannot claim mode 'live'.");
    }
  }

  if (payload.prompt_status !== "draft" || payload.native_reviewer_verified !== false) {
    errors.push("Drafts must explicitly set prompt_status='draft' and native_reviewer_verified=false.");
  }

  if (typeof payload.input !== "string" || !payload.input.trim()) {
    errors.push("input must be a non-empty string.");
  }

  const cap = typeof payload.capability === "string" ? payload.capability.trim().toLowerCase() : "";
  if (["translate", "field_extraction", "transcribe", "numeric_preservation"].includes(cap)) {
    if (typeof payload.expected_output !== "string" || !payload.expected_output.trim()) {
      errors.push(`expected_output is required for capability '${cap}'.`);
    }
  }

  const metrics = payload.metrics ?? {};
  if (!metrics || typeof metrics !== "object" || Array.isArray(metrics) || Object.keys(metrics).length > 0) {
    errors.push("Drafts must not invent evaluation metrics (metrics must be {}).");
  }

  return errors;
}

export function createEmptyDraft(index = 1) {
  return {
    product: "mayura",
    capability: "translate",
    input_id: `draft_${String(index).padStart(3, "0")}`,
    language: "hi-IN",
    evaluation_type: "draft_unreviewed",
    status: "draft",
    mode: "offline_fixture",
    prompt_status: "draft",
    native_reviewer_verified: false,
    category: "code_mix_numbers",
    input: "",
    expected_output: "",
    metrics: {},
  };
}
