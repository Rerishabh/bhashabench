import React from "react";
import { AlertTriangle, CheckCircle2, Info, Wrench } from "lucide-react";
import { ModeBadge } from "./Badges";

const VERIFIED_ITEMS = [
  { name: "Saaras v4 transcription", detail: "Round-trip STT scoring across 90 shootout clips and 18 multilingual pilot clips." },
  { name: "Three-way TTS benchmark", detail: "Bulbul v3, Bulbul v4-flash, and Sarvam's latest early-access TTS model (90 runs, 30/30 per model)." },
  { name: "Nine-language TTS pilot", detail: "18 records across Bengali, Tamil, Telugu, Marathi, Gujarati, Kannada, Malayalam, Punjabi, Odia." },
  { name: "Mayura translation", detail: "Live smoke translations with deterministic numeric preservation checks." },
  { name: "Document AI parse/extract", detail: "Async job submission, polling, and structured block extraction on synthetic invoice." },
  { name: "Sarvam Prism decisions", detail: "NoUL structured evaluation scoring (0.9772) on Mayura output." },
  { name: "Token Factory (Sarvam 105B)", detail: "Live model discovery and Hindi-English numeric preservation completion." },
  { name: "Dictate transcription", detail: "Codemix speech transcription on 4.69 s synthetic Hindi-English audio." },
  { name: "Voice Agents CALL smoke test", detail: "1 completed headless 16 kHz CALL session (close_code 1000) capturing full utterance." },
];

const DISCOVERIES = [
  {
    title: "1. Voice Agents CALL readiness & leading-silence workaround",
    body: "CALL mode in sarvam-conv-ai-sdk uses wait_for_connect() (WebSocket open) rather than waiting for server.action.interaction_connected. Streaming 4.5 s of leading zero-PCM16 silence (225 chunks) before speech allowed the server interaction and initial greeting behavior to settle without clipping the user's opening words.",
  },
  {
    title: "2. Numeric normalization across scripts & Hindi number words",
    body: "Indian vs Western comma grouping, decimal commas, Indic digits across 9 scripts, ten-language month names, and Hindi cardinal number words (पच्चीस, एक हज़ार चार सौ निन्यानवे) all affect entity F1.",
  },
  {
    title: "3. WER/CER limitations across scripts & transliteration",
    body: "Surface WER/CER penalizes valid script differences (25 December vs 25 दिसंबर) and spoken number words (1499 vs एक हज़ार चार सौ निन्यानवे), making entity-level numeric preservation essential.",
  },
  {
    title: "4. Document AI asynchronous job handling",
    body: "Document AI uses a start-job, poll-status, fetch-results lifecycle (6.43 s observed in live smoke) rather than a single synchronous response.",
  },
];

const LIMITATIONS = [
  "Hindi spoken-number parser covers cardinals only. Fractions (डेढ़, ढाई, सवा, साढ़े, पौने), ordinals (पहला, तीसरा), spoken decimals and negatives, teens-hundreds (पंद्रह सौ), and indefinite plurals (हज़ारों, लाखों) are excluded.",
  "Draft/unreviewed multilingual pilot prompts and locale month endings still need native-speaker review.",
  "One synthetic Voice Agents CALL session is not a production reliability benchmark.",
  "Sarvam Prism NoUL thresholds are not calibrated against human-labelled data.",
  "Language-specific evaluation metric limitations: Telugu and Hindi spoken numbers are supported, while other languages still require digit-formatted numbers.",
];

export default function BetaFindings() {
  return (
    <div className="space-y-12">
      {/* Header */}
      <section className="space-y-2">
        <div className="text-xs font-mono uppercase tracking-wider text-accent">
          Beta Testers Track · Engineering Report
        </div>
        <h2 className="text-2xl font-semibold text-primary">Beta Findings &amp; Evidence Classification</h2>
        <p className="text-sm text-secondary max-w-3xl">
          Verified capabilities, SDK &amp; protocol discoveries, and explicit limitations observed while
          building BhashaBench against Sarvam AI APIs.
        </p>
      </section>

      {/* Evidence Classification */}
      <section className="grid grid-cols-1 md:grid-cols-2 gap-4">
        <div className="rounded-xl bg-surface border border-success/30 p-4 space-y-2">
          <ModeBadge mode="live" />
          <p className="text-xs text-secondary leading-relaxed">
            Actual API interaction with saved response from Sarvam AI endpoints (Mayura, Document AI,
            Prism, Token Factory, Dictate, TTS benchmarks, and Voice Agents CALL smoke test).
          </p>
        </div>
        <div className="rounded-xl bg-surface border border-warning/30 p-4 space-y-2">
          <ModeBadge mode="offline_fixture" />
          <p className="text-xs text-secondary leading-relaxed">
            Locally generated or synthetic test evidence used to verify adapter contracts, error
            classification, and evaluator behavior without network calls.
          </p>
        </div>
      </section>

      {/* What Worked */}
      <section className="space-y-4">
        <div className="flex items-center gap-2.5">
          <CheckCircle2 className="w-5 h-5 text-success" />
          <h3 className="text-lg font-semibold text-primary">What Worked (Evidence-Backed)</h3>
          <ModeBadge mode="live" />
        </div>
        <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
          {VERIFIED_ITEMS.map((item) => (
            <div
              key={item.name}
              className="rounded-xl bg-surface border border-white/10 p-4"
            >
              <div className="space-y-1">
                <div className="text-sm font-medium text-primary">{item.name}</div>
                <div className="text-xs text-secondary">{item.detail}</div>
              </div>
            </div>
          ))}
        </div>
      </section>

      {/* Engineering Discoveries */}
      <section className="space-y-4">
        <div className="flex items-center gap-2">
          <Wrench className="w-5 h-5 text-accent" />
          <h3 className="text-lg font-semibold text-primary">Engineering Discoveries</h3>
        </div>
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          {DISCOVERIES.map((d) => (
            <div key={d.title} className="rounded-xl bg-surface border border-white/10 p-4 space-y-1.5">
              <div className="text-sm font-semibold text-primary">{d.title}</div>
              <p className="text-xs text-secondary leading-relaxed">{d.body}</p>
            </div>
          ))}
        </div>
      </section>

      {/* Known Limitations */}
      <section className="space-y-4">
        <div className="flex items-center gap-2">
          <AlertTriangle className="w-5 h-5 text-warning" />
          <h3 className="text-lg font-semibold text-primary">Known Limitations</h3>
        </div>
        <div className="rounded-xl bg-surface border border-warning/25 p-5">
          <ul className="grid grid-cols-1 md:grid-cols-2 gap-2.5 text-xs text-secondary">
            {LIMITATIONS.map((lim) => (
              <li key={lim} className="flex items-start gap-2">
                <Info className="w-3.5 h-3.5 text-warning shrink-0 mt-0.5" />
                <span>{lim}</span>
              </li>
            ))}
          </ul>
        </div>
      </section>
    </div>
  );
}
