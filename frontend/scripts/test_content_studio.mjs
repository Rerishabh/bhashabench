import assert from "node:assert/strict";
import {
  createEmptyDraft,
  sanitizeExportData,
  validateDraftRecord,
  validateJsonText,
} from "../src/utils/contentStudio.js";

// 1. Valid draft
const valid = {
  ...createEmptyDraft(1),
  input: "Order 25 December ko deliver hoga.",
  expected_output: "ऑर्डर 25 दिसंबर को डिलीवर होगा।",
};
assert.deepEqual(validateDraftRecord(valid), []);

// 2. Invalid cases
assert.ok(validateDraftRecord({ ...valid, language: "" }).some((e) => e.includes("language")));
assert.ok(validateDraftRecord({ ...valid, language: "xx-XX" }).some((e) => e.includes("not supported")));
assert.ok(validateDraftRecord({ ...valid, capability: "" }).some((e) => e.includes("capability")));
assert.ok(validateDraftRecord({ ...valid, mode: "live" }).some((e) => e.includes("cannot claim mode 'live'")));
assert.ok(validateDraftRecord({ ...valid, prompt_status: "verified" }).some((e) => e.includes("prompt_status")));
assert.ok(validateDraftRecord({ ...valid, native_reviewer_verified: true }).some((e) => e.includes("native_reviewer_verified")));
assert.ok(validateDraftRecord({ ...valid, expected_output: "" }).some((e) => e.includes("expected_output")));
assert.ok(validateDraftRecord({ ...valid, metrics: { f1: 1.0 } }).some((e) => e.includes("metrics")));
assert.equal(validateJsonText("{bad json").ok, false);
assert.equal(validateJsonText('{"ok": true}').ok, true);

// 3. Export sanitization
const dirty = {
  url: "https://bucket.s3.amazonaws.com/f.pdf?X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Credential=ASIA1234567890ABCDEF",
  aws: "ASIA1234567890ABCDEF",
  notes: "sk_test_1234567890 Bearer abcdef123456 SARVAM_API_KEY=secret123",
  api_key: "drop-me",
  model: "sarvam-latest-tts",
  text: "25 December ₹1499",
};
const res = sanitizeExportData(dirty);
assert.equal(res.sanitized, true);
assert.ok(res.redactionCount >= 5);
assert.equal("api_key" in res.data, false);
assert.ok(!res.data.url.includes("X-Amz-"));
assert.ok(!res.data.aws.includes("ASIA"));
assert.ok(!res.data.notes.includes("sk_test_"));
assert.ok(!res.data.notes.includes("SARVAM_API_KEY="));
assert.equal(res.data.model, "sarvam-latest-tts");
assert.equal(res.data.text, "25 December ₹1499");

console.log("All Content Studio JS validation & sanitization tests passed.");
