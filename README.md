# BhashaBench

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white)
![Sarvam AI](https://img.shields.io/badge/Sarvam_AI-Multilingual_Integrations-6F42C1)
![pytest](https://img.shields.io/badge/pytest-1219_passed-0A9EDC?logo=pytest&logoColor=white)
![Hackathon](https://img.shields.io/badge/Sarvam_Hackathon-Beta_Testers-1F6FEB)
![Benchmark](https://img.shields.io/badge/Benchmark-3_TTS_Models-2EA043)
![Evaluations](https://img.shields.io/badge/Evaluations-180_Successful-8957E5)

**Making Indian-language AI measurable.**

**Sarvam Year-End Hackathon 2026**  
**Track:** Beta Testers  
**Category:** Multilingual AI Evaluation & Reliability Engineering

BhashaBench is a reproducible multilingual AI evaluation platform focused on Indian-language applications.

It combines a deterministic evaluation engine, isolated Sarvam AI adapters, multilingual reference samples, speech-generation benchmarking, numeric-preservation analysis, and an interactive evaluation dashboard.

Its goal is to make multilingual AI performance measurable beyond a single broad accuracy score.

## Problem Statement

Transcription and speech quality cannot be captured by a single metric.

A system can produce a plausible sentence while dropping a number, changing an entity, mishandling a Hindi-English language switch, or producing inconsistent results across repeated requests.

BhashaBench evaluates these dimensions independently so developers can identify where model outputs differ, investigate reliability issues, and make evidence-based comparisons.

## Core Features

- Pure Python Word Error Rate (WER) and Character Error Rate (CER) with Unicode-aware normalization.
- Numeric and entity multiset F1 scores that penalize missing and extra occurrences.
- Script-distribution similarity for Latin and Devanagari text.
- Numeric preservation across Indian-language digits, currencies, dates, decimal values, and supported number expressions.
- Language-aware month-name normalization across ten Indian languages and English.
- A 24-record Hindi-English reference dataset.
- Isolated Sarvam AI adapters for chat, speech-to-text, and text-to-speech.
- Public Bulbul v3 and v4-flash TTS integrations.
- An isolated, environment-configured adapter for Sarvam's latest TTS model.
- Three-way TTS benchmark runner with optional Saaras speech-to-text round-trip evaluation.
- Configurable repeated benchmark runs with per-model and per-prompt statistics.
- Median, mean, p95, minimum, and maximum latency analysis.
- Nine-language multilingual TTS pilot across Bulbul v3 and v4-flash.
- Mayura translation integration with numeric and entity preservation evaluation.
- Document AI Parse and Extract integration with field-level evaluation.
- Sarvam Prism integration for structured evaluation decisions.
- Token Factory integration for runtime model discovery and cross-model evaluation.
- Dictate integration for long-form speech transcription evaluation.
- Voice Agents (Samvaad) integration for conversational numeric-preservation evaluation (offline-tested; one synthetic live `call`-mode smoke session completed).
- Shared evaluation records with explicit `live`, `offline_fixture`, and `imported` modes.
- Streamlit dashboard for benchmark exploration, comparisons, audio playback, transcripts, and integration evidence.
- FastAPI health and evaluation endpoints.
- Automated offline tests for metrics, API validation, adapters, benchmark functionality, dashboard behavior, and integration workflows.

## Architecture

BhashaBench separates deterministic evaluation, model integration, benchmark execution, and result visualization.

### 1. Deterministic Evaluation Engine

`backend/app/metrics/`

Contains pure Python evaluation functions.

Implemented metrics include:

- WER
- CER
- Numeric multiset F1
- Entity phrase multiset F1
- Script-distribution similarity
- Language-aware numeric preservation extensions

Scores are reproducible and do not require internet access, a database, or model access.

### 2. Model Adapter Layer

`backend/app/adapters/`

Contains isolated integrations:

- `sarvam_llm.py` — optional Sarvam chat-completions integration.
- `sarvam_stt.py` — Saaras speech-to-text integration.
- `sarvam_tts.py` — public Bulbul TTS integration (`bulbul:v3`, `bulbul:v4-flash`).
- `sarvam_beta_tts.py` — environment-configured integration for Sarvam's latest TTS model, represented publicly by the neutral alias `sarvam-latest-tts`.
- `mayura_adapter.py` — Mayura translation integration.
- `document_ai_adapter.py` — Document AI Parse and Extract integration.
- `prism_adapter.py` — structured evaluation decisions using Sarvam Prism.
- `token_factory_adapter.py` — runtime model discovery and cross-model text evaluation.
- `dictate_adapter.py` — Dictate transcription and text-quality evaluation.
- `voice_agents_adapter.py` — headless Voice Agents conversations and reply evaluation.

These adapters remain separate from the deterministic evaluation engine.

### 3. Benchmark and Workflow Layer

- `backend/scripts/benchmark_tts_3way.py` — three-way TTS benchmarking with optional Saaras STT round-trip scoring.
- `backend/scripts/pilot_multilingual_tts.py` — multilingual TTS pilot execution.
- `backend/scripts/audit_multilingual_compat.py` — language and speaker compatibility checks.
- `backend/scripts/evaluate_numeric_day5.py` — numeric-preservation evaluation.
- `backend/scripts/smoke_phase1_live.py` — gated live smoke testing for Phase 1 integrations.
- `backend/scripts/smoke_phase2_live.py` — gated live smoke testing for Token Factory and Dictate.
- `backend/scripts/smoke_phase3_live.py` — gated live smoke testing for Voice Agents.
- `backend/app/phase1_workflow.py` — shared Phase 1 evaluation workflow.

### 4. API and Dashboard

- `backend/app/main.py` — FastAPI health and text-pair evaluation endpoints.
- `dashboard/app.py` — Streamlit dashboard for benchmark results and integration evidence.

Generated audio, reports, and live integration records are stored under `outputs/`, which is excluded from Git.

## Evaluation Metrics

| Metric | Method | Direction | Range |
| --- | --- | --- | --- |
| `wer` | Word Error Rate | Lower is better | `>= 0.0`, can exceed `1.0` |
| `cer` | Character Error Rate | Lower is better | `>= 0.0`, can exceed `1.0` |
| `numeric_accuracy` | Numeric multiset F1 | Higher is better | `[0.0, 1.0]` |
| `entity_accuracy` | Entity multiset F1 | Higher is better | `[0.0, 1.0]` or `null` |
| `code_switch_accuracy` | Script-distribution similarity | Higher is better | `[0.0, 1.0]` |

Despite their names, `numeric_accuracy` and `entity_accuracy` are multiset F1 scores, not simple correct/total accuracy. They use the harmonic mean of precision and recall over occurrences.

### Metric Details

**WER**

Levenshtein word edit distance divided by the normalized reference word count. Insertions can result in values above 1. An empty reference scores 0 for an empty hypothesis and 1 otherwise.

**CER**

Levenshtein character edit distance divided by normalized reference characters after spaces are removed. Empty-reference behavior follows the same safe convention as WER.

**Numeric Accuracy**

Multiset F1 over extracted numeric occurrences.

- Repeated values remain significant.
- Missing and extra numbers reduce the score.
- Leading and trailing zeroes are canonicalized (`3.50` equals `3.5`).
- Valid Western and Indian comma grouping is treated as thousands grouping (`1,000` = 1000; `₹1,50,000` = 150000).
- A single comma followed by one or two digits can be treated as a decimal comma (`1,5` = 1.5).
- Other comma-joined digits are treated as separate numbers.
- Currency categories are normalized.
- Supported Indic digits are converted to their numeric equivalents.
- Supported date expressions are normalized into canonical date representations.
- Supported English and native-language number scales are recognized.
- Repeated occurrences are preserved rather than collapsed into a set.

The native-language number parser has documented limitations. It does not cover every possible spoken-number construction, abbreviation, or scale combination.

**Entity Accuracy**

Multiset F1 over normalized full entity phrases.

- A phrase matches only as a complete phrase.
- Repeated occurrences remain significant.
- The score is `null` if either entity list is omitted.
- Both explicitly empty lists score 1.

**Code-Switch Accuracy**

Measures Latin versus Devanagari script-distribution similarity using one minus the total-variation distance between token proportions.

This is not semantic preservation or a complete language-switch detector. Two texts with the same script distribution can score highly despite different meanings. Romanized Hindi counts as Latin script and is not distinguished from English.

Unsupported-script-only inputs have no recognized distribution. They match one another but score zero against supported-script text.

`evaluate_pair()` returns the original five metrics by default. When a language is supplied, it can additionally return the extended numeric-preservation metrics.

BhashaBench intentionally avoids hiding these dimensions inside a single composite reliability score.

## Three-Way TTS Benchmark

`backend/scripts/benchmark_tts_3way.py`

The benchmark compares three TTS configurations across six fixed Hindi (`hi-IN`) and Hindi-English code-mixed prompts.

### Evaluated Configurations

1. **Bulbul v3**
2. **Bulbul v4-flash**
3. **Sarvam's latest TTS model**, represented publicly by the neutral alias `sarvam-latest-tts`.

### Prompt Coverage

The six prompts cover:

- Hindi greeting
- Hindi numbers and dates
- Hindi conversation
- Code-mixed greeting
- Code-mixed numbers
- Code-mixed conversation

### Benchmark Capabilities

- TTS generation and audio saving.
- Full-response latency measurement.
- Audio size and format recording.
- Sanitized request metadata.
- Optional Saaras STT round-trip evaluation.
- CER and WER calculation against reference text.
- Configurable repeated runs using `--repeats`.
- Per-model and per-prompt aggregation.
- Minimum, median, mean, p95, and maximum latency statistics.
- Dry-run configuration validation without API calls.
- JSON and CSV benchmark reports.
- Configurable output directory using `--output-dir`.

## Five-Repeat Benchmark Results

**Day 3: 180 successful evaluations across three TTS configurations.**

The benchmark was executed with five repetitions per prompt and model.

| Evaluation | Result |
| --- | ---: |
| TTS configurations | 3 |
| Prompts per configuration | 6 |
| Repetitions per prompt | 5 |
| TTS generations | 90/90 successful |
| STT evaluations | 90/90 successful |
| Total evaluations | 180 |
| Reported failures | 0 |

### Model Comparison

| Model | TTS Success | Median Latency | Mean Latency | p95 Latency | Maximum Latency | Mean CER | Mean WER |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bulbul:v3` | 30/30 | 1,225.1 ms | 1,296.2 ms | 1,839.7 ms | 2,148.7 ms | 0.0250 | 0.0303 |
| `bulbul:v4-flash` | 30/30 | 891.0 ms | 1,003.4 ms | 1,655.1 ms | 3,296.1 ms | 0.0179 | 0.0256 |
| `sarvam-latest-tts` | 30/30 | 1,225.1 ms | 1,243.5 ms | 1,776.2 ms | 2,213.0 ms | 0.0196 | 0.0287 |

### Key Findings

**1. Bulbul v4-flash recorded the lowest median latency.**

Its median latency was 891.0 ms, compared with 1,225.1 ms for both Bulbul v3 and the latest TTS configuration.

This represents approximately 27.3% lower median latency than the other two configurations in this benchmark session.

**2. Bulbul v4-flash recorded the lowest mean latency.**

Its mean latency was 1,003.4 ms, approximately 19.3% lower than the latest TTS configuration.

It also recorded the lowest mean CER and WER in this experiment.

However, its maximum observed latency was 3,296.1 ms, higher than the maximum observed for the other two configurations.

**3. Repeated evaluation exposed numeric-format discrepancies.**

The `mix_numbers` prompt used this reference:

`आपका order 25 December को deliver होगा और total amount 1499 रुपये है।`

Across all 15 model repetitions, Saaras produced a transcript containing:

`आपका order 25 December को deliver होगा और total amount ₹1499 है।`

This produced a recurring CER of 0.1071 and WER of 0.1538.

The discrepancy highlights the importance of distinguishing numeric meaning from surface-form differences. It does not independently establish whether the issue originates in speech generation or speech recognition.

**4. Repeated evaluation detected intermittent round-trip substitutions.**

Two notable discrepancies appeared in the Bulbul v3 results:

- `mix_numbers`, repetition 3: the transcript contained `25 January` instead of the reference `25 December`.
- `hi_conversation`, repetition 2: the transcript contained `आए` instead of the reference `रहे`.

These are observed TTS-to-STT round-trip discrepancies. Their source has not yet been established through independent audio inspection.

**5. Repeated runs provide more useful evidence than single-run snapshots.**

The five-repeat experiment exposed inconsistencies that would have been easy to miss in a single-run benchmark.

### Benchmark Interpretation and Limitations

These results represent one benchmark session using six prompts and five repetitions per model/prompt combination.

They should be interpreted as descriptive experimental observations, not statistically conclusive model rankings or production latency guarantees.

In particular:

- The p95 values are calculated from 30 observations per model using linear interpolation. They are not production-scale latency SLO measurements.
- Latency represents full-response wall-clock time.
- CER and WER measure the combined TTS-to-STT round trip. They can include speech-recognition, pronunciation, transcription, and text-normalization effects.
- A transcript discrepancy does not independently prove that the TTS model generated incorrect speech.
- Audio file size is not a direct measure of speech quality.
- No subjective voice-quality ranking is claimed.
- Further repetitions, additional prompts, and independent audio inspection are needed for stronger conclusions.

## Multilingual TTS Pilot

**Day 4: Nine additional Indian languages tested across two public TTS configurations.**

The multilingual pilot expands beyond the original Hindi and Hindi-English benchmark.

### Languages

| Language | Code |
| --- | --- |
| Bengali | `bn-IN` |
| Tamil | `ta-IN` |
| Telugu | `te-IN` |
| Marathi | `mr-IN` |
| Gujarati | `gu-IN` |
| Kannada | `kn-IN` |
| Malayalam | `ml-IN` |
| Punjabi | `pa-IN` |
| Odia | `od-IN` |

Together with Hindi, the evaluation framework covers ten Indian-language targets.

### Pilot Results

| Model | Successful TTS calls | Languages tested | Mean latency |
| --- | ---: | ---: | ---: |
| Bulbul v3 | 9/9 | 9 | 1,578.28 ms |
| Bulbul v4-flash | 9/9 | 9 | 1,117.73 ms |
| **Total** | **18/18** | **9** | |

Both models successfully generated audio for all nine pilot languages.

In this particular pilot run, v4-flash recorded approximately 29.2% lower mean latency than v3 and was faster in all nine language comparisons.

These are single-run observations, not repeated benchmark results or production latency guarantees.

### Multilingual Evaluation Workflow

The pilot runner:

- Uses explicit language-specific speaker mappings.
- Separates Bulbul v3 and v4-flash speaker identifiers.
- Generates WAV audio.
- Optionally sends generated audio to Saaras for transcription.
- Records latency, transcripts, CER, and WER.
- Saves JSON and CSV results.
- Supports dry-run configuration validation.

### Interpretation Limitations

Raw CER and WER across different scripts should not automatically be compared as equivalent measures of language quality.

Differences in number normalization, transliteration, loanwords, punctuation, and written conventions can affect these scores.

The current pilot uses draft reference prompts that have not all been verified by native speakers. Successful API responses demonstrate integration functionality, not human-validated speech quality.

## Day 5: Numeric Preservation

BhashaBench extends numeric evaluation beyond Western digits and simple decimal extraction.

`backend/app/metrics/numeric.py`

The numeric-preservation module evaluates whether important numerical information survives transcription and translation.

### Supported Normalization

- Indic digits from the supported scripts.
- Western and Indian comma grouping.
- Decimal normalization.
- Currency category normalization.
- Supported date formats.
- English number scales such as thousand, lakh, crore, million, and billion.
- Supported native-language scale words.
- Telugu spoken-number parsing for supported constructions.
- Language-aware month-name recognition.

### Date Handling

Supported month names are normalized into canonical date representations.

For example:

- `28 December`
- `28 दिसंबर`

Both can normalize to:

`DATE:12-28`

Ambiguous numeric dates are not automatically guessed.

### Important Limitations

The parser is intentionally conservative and does not claim complete natural-language number understanding.

Examples of remaining limitations include:

- Some native-language hundreds and thousands constructions.
- Abbreviated scale words.
- Certain chained number-scale expressions.
- Ambiguous numeric dates.
- Unreviewed native-language month variants and case endings.

These limitations should be considered when interpreting numeric-preservation scores.

## Phase 1: Live Sarvam Integrations

**Phase 1 integrations successfully smoke-tested against live Sarvam APIs.**

Three additional Sarvam products are connected to BhashaBench through a shared evaluation record format.

The live smoke tests verify that actual provider responses can flow through the integration and evaluation pipeline.

### Shared Evaluation Record

`backend/app/metrics/schema.py`

The shared `EvaluationRecord` structure includes:

- Product
- Capability
- Input identifier
- Language
- Evaluation type
- Metrics
- Status
- Evidence path
- Execution mode

This allows different provider integrations to feed a consistent dashboard and evaluation workflow.

### 1. Mayura: Translation Evaluation

`backend/app/adapters/mayura_adapter.py`

Mayura is used to evaluate translation output for preservation of dates, amounts, and numerical information.

**Live verification:**

| Language | Result | Numeric F1 | Latency |
| --- | --- | ---: | ---: |
| Hindi (`hi-IN`) | Successful | 1.0000 | 1,745 ms |
| Tamil (`ta-IN`) | Successful | 1.0000 | 2,317 ms |

Hindi output:

`नियुक्ति 28 दिसंबर को है। राशि ₹1499 है।`

Tamil output:

`appointment டிசம்பர் 28 அன்று உள்ளது. தொகை ₹1499.`

Both translations preserved the expected date and monetary amount.

The Tamil output retains the English word `appointment`, illustrating why numeric preservation must be evaluated separately from overall translation quality.

**Verified:** 2 translations completed, 0 failed.

### 2. Document AI: Document Extraction Evaluation

`backend/app/adapters/document_ai_adapter.py`

Document AI is integrated through separate Parse and Extract operations.

Live testing used one synthetic, single-page invoice.

**Parse result:**

| Metric | Result |
| --- | ---: |
| Status | Completed |
| Pages | 1 |
| Blocks | 8 |
| Tables | 0 |
| Latency | 6,431 ms |

**Extract result:**

| Metric | Result |
| --- | ---: |
| Status | Completed |
| Extraction F1 | 1.0000 |
| Date accuracy | 1.0000 |
| Amount accuracy | 1.0000 |
| Missing required fields | 0 |
| Latency | 5,583 ms |

The extraction workflow successfully evaluated the required invoice fields against known expected values.

This verifies the basic asynchronous Parse and Extract workflow on the test invoice. It does not establish performance across diverse real-world documents or complex table layouts.

**Verified:** 2 operations completed.

### 3. Sarvam Prism: Structured Evaluation Decisions

`backend/app/adapters/prism_adapter.py`

Prism provides structured decisions that can complement deterministic evaluation.

It does not replace the underlying metric calculations.

Live testing used successful Hindi Mayura output as evidence.

**Decision 1: `noul`**

| Metric | Result |
| --- | ---: |
| Status | Completed |
| Latency | 522 ms |
| Returned probability | 0.9772 |
| Failed deterministic checks | 0 |
| Routing result | `auto_pass` |

**Decision 2: `score`**

| Metric | Result |
| --- | ---: |
| Status | Completed |
| Latency | 132 ms |
| Returned score | 2.9406 |
| Highest-category probability | 0.9700 |
| Failed deterministic checks | 0 |
| Routing result | `auto_pass` |

The score decision returned a probability distribution across four preservation categories:

| Category | Probability |
| --- | ---: |
| 0 | 0.0092 |
| 1 | 0.0110 |
| 2 | 0.0098 |
| 3 | 0.9700 |

**Important:** Prism routing thresholds remain uncalibrated placeholders. The probabilities are model outputs, not guaranteed correctness estimates. The successful `auto_pass` results verify the integration and current routing logic, not calibrated decision quality.

**Verified:** 2 decisions completed, 0 failed.

### Phase 1 Summary

| Product | Live operations | Successful | Failed |
| --- | ---: | ---: | ---: |
| Mayura | 2 | 2 | 0 |
| Document AI | 2 | 2 | 0 |
| Prism | 2 | 2 | 0 |
| **Total** | **6** | **6** | **0** |

These are functional smoke tests, not statistically robust benchmarks or evidence of production readiness.

### Reproducible Live Evidence

The live smoke-test runner stores results separately:

```text
outputs/
└── phase1_integrations/
    ├── live_smoke_mayura.json
    ├── live_smoke_document_ai.json
    └── live_smoke_prism.json
```

Generated live records and supporting evidence are excluded from Git.

## Phase 2: Live Sarvam Integrations

**Phase 2 integrations successfully smoke-tested against live Sarvam APIs.**

Token Factory and Dictate have completed live API smoke tests using the verified `sarvamai==0.1.52` SDK contracts.

Both integrations feed the shared evaluation record structure. Live evidence is saved separately from offline fixtures and imported records.

### Live Integration Results

| Product | Live operations | Result | Verified metrics |
| --- | ---: | --- | --- |
| Token Factory | Model discovery + 2 completions | 3/3 completed | Numeric F1: 1.0000 for both `sarvam-105b` and `gemma4` |
| Dictate | 1 transcription | 1/1 completed | WER: 0.1538; CER: 0.1071; Numeric F1: 1.0000 |

### 1. Token Factory: Cross-Model Evaluation

`backend/app/adapters/token_factory_adapter.py`

Token Factory enables evaluation across multiple discovered models using a shared prompt and deterministic evaluation metrics.

The adapter records:

- Runtime model discovery.
- Model-specific response text.
- Full-response latency.
- Token usage.
- Request metadata.
- Completion status.
- Numeric preservation metrics.

**Runtime model discovery**

The live `list_models_v2` request returned 14 models:

1. `glm5.3-flash`
2. `glm5.3`
3. `gemma4`
4. `sarvam-105b`
5. `sarvam-105b-conversations`
6. `deepseekv4.1-flash-1017`
7. `deepseekv4.1-flash-1017-interactive`
8. `deepseekv4.1-flash-1214`
9. `clef`
10. `sarvam-prism`
11. `embeddinggemma-2`
12. `qwen38-27b`
13. `deepseekv4-pro`
14. `kimi-k3.1-pro`

**Two-model, single-prompt comparison**

| Model | Latency | Completion tokens | Reasoning tokens | Total tokens | Numeric F1 | Exact numeric match |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `sarvam-105b` | 3,905 ms | 1,029 | 1,005 | 1,082 | 1.0000 | Yes |
| `gemma4` | 795 ms | 22 | 0 | 78 | 1.0000 | Yes |

Both models preserved the expected entities:

- `DATE:12-28`
- `INR:1499`

Both completions returned successfully with `finish_reason=stop`.

The single-prompt experiment verifies runtime discovery, multi-model execution, response capture, and deterministic numeric evaluation.

It is not a statistically robust comparison of general model quality. The observed latency difference should not be attributed solely to reasoning tokens.

### 2. Dictate: Speech Transcription Evaluation

`backend/app/adapters/dictate_adapter.py`

Dictate is integrated to evaluate long-form speech transcription and compare the raw transcript with the returned finished text.

The evaluation records:

- Transcription status.
- Model identifier.
- Full-response latency.
- Audio duration and word count.
- Raw transcript.
- Finished text.
- WER and CER.
- Numeric precision, recall, and F1.
- Numeric exact-match status.
- Extracted date and currency entities.

**Live verification**

| Metric | Result |
| --- | ---: |
| Model | `dictate-v1-2026-11-11` |
| Status | Completed |
| Audio duration | 4.693 seconds |
| Audio words | 12 |
| Latency | 1,360 ms |
| WER | 0.1538 |
| CER | 0.1071 |
| Numeric precision | 1.0000 |
| Numeric recall | 1.0000 |
| Numeric F1 | 1.0000 |
| Exact numeric match | Yes |

**Input audio**

`datasets/synthetic_dictate_hi_en.wav`

The sample is a Bulbul v3-generated Hindi-English audio clip.

**Raw transcript and finished text**

Both returned:

`आपका order 25 December को deliver होगा और total amount ₹1499 है।`

The reference text was:

`आपका order 25 December को deliver होगा और total amount 1499 रुपये है।`

The WER and CER reflect the surface-form difference between `₹1499` and `1499 रुपये`.

The numeric evaluator independently normalized both representations and preserved:

- `DATE:12-25`
- `INR:1499`

The raw transcript and finished text were identical in this smoke test. Therefore, the result verifies the transcription integration and evaluation workflow, not measurable text-cleanup improvement.

**Scope limitation:** The input is synthetic, model-generated audio rather than an independently recorded human voice. This test does not establish real-world speech recognition accuracy.

### Phase 2 Summary

| Product | Live operations | Successful | Failed |
| --- | ---: | ---: | ---: |
| Token Factory | 3 | 3 | 0 |
| Dictate | 1 | 1 | 0 |
| **Total** | **4** | **4** | **0** |

These are functional smoke tests, not statistically robust benchmarks or evidence of production readiness.

### Reproducible Live Evidence

```text
outputs/
└── phase2_integrations/
    ├── live_smoke_token_factory.json
    └── live_smoke_dictate.json
```

Generated live evidence files are gitignored and remain local artifacts.

## Phase 3: Voice Agents

**Status: implemented and tested offline; one synthetic live `call`-mode smoke session completed (`error: None`, `close_code: 1000`, `completion: server_disconnected`) and captured the full utterance (`DATE:12-25` and `INR:1499`). The `1.0` precision/recall/F1 (`exact_match=True`) score was obtained by locally re-scoring the saved transcript pair after adding Hindi number-word normalization—not from a second live API call.**

`backend/app/adapters/voice_agents_adapter.py`

The adapter plays a recording to a Sarvam Voice Agent (Samvaad) and checks whether the agent's reply keeps the dates, amounts and numbers that were spoken. It uses `sarvam-conv-ai-sdk==1.1.1`. PyAudio, a microphone and speakers are not needed.

### Workflow

1. Open a `chat` or `call` interaction (`SARVAM_VOICE_AGENT_INTERACTION_TYPE`, default `chat`):
   - In `chat` mode, wait for `server.action.interaction_connected`, then wait briefly for a greeting so that it is not taken for the user's words.
   - In `call` mode, wait for WebSocket connection (`wait_for_connect()`) and begin streaming immediately.
2. Send the recording:
   - In `chat` mode, `send_voice_note` sends the recording as a single voice note (`client.media.audio`). Sarvam transcribes it and the agent replies.
   - In `call` mode, `send_audio` streams 16 kHz mono 16-bit PCM in 20 ms chunks (`client.media.audio_chunk`) with `4.5 s` of leading silence (`225` chunks) before speech and `0.5 s` of trailing silence (`25` chunks), emitting `call_audio.started`, `call_audio.speech_started`, and `call_audio.completed`. Sarvam's audio arrives on `audio_callback` and transcripts/text arrive on `transcript_callback` / `text_callback` — still headlessly without PyAudio.
3. Finish when a complete reply has arrived (and no text or audio stream is still pending) and nothing follows for 3 seconds, or in `call` mode when the server closes normally (`close_code: 1000`) with both user and agent transcripts present. Every wait has a time limit.
4. Close the session, also after a failure.

The user transcript, the agent reply, the interaction ID, the event types and the latency are saved separately. API keys and organization, workspace and app IDs are not saved.

### Audio

Input must be a 16-bit mono PCM WAV file. Other formats are rejected. In `chat` mode, the SDK documents 48 kHz raw PCM for voice notes, so `datasets/synthetic_dictate_hi_en.wav` (22,050 Hz) is resampled to 48 kHz in memory. In `call` mode, the input is resampled to 16 kHz mono 16-bit PCM in memory. Both rates are recorded.

### Scores

The expected values of the test recording are `DATE:12-25` and `INR:1499`. The reply is scored with `backend/app/metrics/numeric.py`: precision, recall, F1, exact match, and the preserved, missing and unexpected values. The wording is not compared.

Session success and preservation are separate results: a session can complete while the agent loses the amount. If the reply has an expected value that the user transcript lacks, the session is not scored, because the two texts may be mixed up.

### Agent Setup

In the Sarvam agents platform, the agent needs:

- A committed version.
- Hindi as an allowed language.
- An instruction to repeat the delivery date and total amount that it hears. The recording states both but does not ask for a confirmation.

Set these variables in the environment or in `backend/.env`:

- `SARVAM_VOICE_AGENT_API_KEY` (create it under **Settings → API Key** in the Voice Agents dashboard)
- `SARVAM_VOICE_AGENT_ORG_ID`
- `SARVAM_VOICE_AGENT_WORKSPACE_ID`
- `SARVAM_VOICE_AGENT_APP_ID`
- `SARVAM_VOICE_AGENT_VERSION` (optional; the default is the latest committed version)
- `SARVAM_VOICE_AGENT_INTERACTION_TYPE` (optional; `chat` or `call`, default `chat`. Apps configured for `call` only return HTTP 404 when requested as `chat`.)

Voice Agents never uses `SARVAM_API_KEY`, and the other products never use the Voice Agents key. A value in the environment takes precedence over `backend/.env`.

If authentication fails, the runner prints the HTTP status, Sarvam's error code if there is one, and the step that failed. It never prints keys, IDs or signed URLs.

### Running the Smoke Test

The default is a dry run: no API calls, no `.env` reads and no output files.

```powershell
.\.venv\Scripts\python.exe backend\scripts\smoke_phase3_live.py --product voice_agents
```

This command holds one real conversation and may use credits:

```powershell
.\.venv\Scripts\python.exe backend\scripts\smoke_phase3_live.py --product voice_agents --live
```

The result is saved to `outputs/phase3_integrations/live_smoke_voice_agents.json`, with the transcripts in the `evidence` folder next to it. Existing results are never overwritten. Sessions that Sarvam never answered are not saved.

### Limitations

- In chat interactions the SDK does not label who is speaking. Unless the server sends labelled transcripts, the first text after the recording is taken as the user transcript, which is the order that the SDK documents.
- The SDK has no event for the end of a reply. A message that arrives after the 3-second pause is missed.
- Common Hindi cardinals (`0–99`), `सौ`/`हज़ार`/`लाख`/`करोड़` scales, Hindi word dates, and INR amounts are normalized in `backend/app/metrics/numeric.py` (with repeated values handled via multiset matching, so a repeated value still lowers precision). Unsupported Hindi constructions remain unparsed: teens-hundred forms above 9 (`पंद्रह सौ`), fractions (`डेढ़`, `ढाई`, `सवा`, `साढ़े`, `पौने`), ordinals (`पहला`, `तीसरा`), indefinite plurals (`हजारों`, `लाखों`), and spoken decimals/negatives (`दशमलव`, `माइनस`).
- The agent's spoken audio is not evaluated, and named entities such as people or places are not scored.
- The recording is one synthetic clip. It cannot show how an agent performs in real conversations.

## Integration Modes

BhashaBench keeps three result sources separate:

| Mode | Meaning |
| --- | --- |
| `live` | Actual responses from provider APIs |
| `offline_fixture` | Synthetic or predefined results used to test the pipeline |
| `imported` | Results produced outside BhashaBench |

The dashboard allows these modes to be inspected independently. Sources are never combined into one result set.

Phase 1 and Phase 2 integration views have independent source selection. Phase 2 sidebar filters do not apply to that section.

## Interactive Dashboard

`dashboard/app.py`

The Streamlit dashboard provides a visual interface for exploring benchmark and integration results.

### Dashboard Sections

**Day 4: Multilingual Pilot**

- Language-level pilot overview.
- Successful and failed API call counts.
- Language-match verification.
- Side-by-side Bulbul v3 and v4-flash latency comparisons.
- Grouped latency charts.

**Day 5: Numeric Preservation**

- Precision, recall, and F1 metrics.
- Exact-match rate.
- Model comparison.
- CER and WER alongside numeric-preservation scores.
- Individual evaluation records.

**Phase 1 Integrations**

- Separate LIVE and OFFLINE FIXTURE result views.
- Mayura translation records.
- Document AI Parse and Extract results.
- Prism structured decisions and probability distributions.
- Integration-level status and metric summaries.

**Phase 2 Integrations**

- Separate LIVE and OFFLINE FIXTURE result views when corresponding records exist.
- Token Factory model discovery and completion records.
- Model comparison and token-usage information.
- Dictate transcription records.
- WER, CER, and numeric-preservation metrics.
- Raw transcript and finished-text comparison.

**Phase 3 Integrations**

- Separate LIVE and OFFLINE FIXTURE result views when corresponding records exist.
- Voice Agents session counts, reply latency and numeric-preservation scores.
- User and agent transcripts with expected, preserved and missing values.

**Audio and Transcript Explorer**

- Expandable audio records.
- Saved WAV playback.
- Associated transcripts.
- Evaluation metadata.

**Run Details**

- Individual benchmark records.
- Model and language metadata.
- Execution details and results.

The dashboard is designed to distinguish successful API execution from successful language evaluation. A completed API request does not automatically imply perfect transcription or translation quality.

## Running the Benchmark

Run these commands from the `backend` directory in Windows PowerShell.

The benchmark requires `SARVAM_API_KEY` and the environment-configured beta model setting in `backend/.env`. Supply the beta speaker through the command line or the corresponding local environment configuration.

### Validate Configuration Without API Calls

```powershell
..\.venv\Scripts\python.exe scripts\benchmark_tts_3way.py --dry-run --beta-speaker YOUR_CONFIGURED_SPEAKER
```

### Run a Standard Benchmark

```powershell
..\.venv\Scripts\python.exe scripts\benchmark_tts_3way.py --with-stt --beta-speaker YOUR_CONFIGURED_SPEAKER
```

### Run Five Repetitions

```powershell
..\.venv\Scripts\python.exe scripts\benchmark_tts_3way.py `
  --with-stt `
  --repeats 5 `
  --beta-speaker YOUR_CONFIGURED_SPEAKER `
  --output-dir ..\outputs\tts_benchmark_3way_r5
```

With six prompts, three configurations, and five repetitions, the run performs up to:

- 90 TTS generations.
- 90 STT evaluations.

### Generated Files

```text
outputs/
└── tts_benchmark_3way_r5/
    ├── audio/
    ├── results.json
    └── summary.csv
```

The JSON report contains individual run records and aggregated statistics by model and prompt. The CSV report contains individual and aggregated benchmark rows.

Generated audio and reports are local benchmark artifacts and are excluded from Git.

## Running Phase 1 Live Smoke Tests

`backend/scripts/smoke_phase1_live.py`

The smoke-test runner supports Mayura, Document AI, and Prism.

Without `--live`, the runner defaults to dry-run behavior. Dry runs make no API calls, do not read `.env`, and do not write results.

Run from the repository root.

### Dry Run

```powershell
.\.venv\Scripts\python.exe backend\scripts\smoke_phase1_live.py --product mayura --dry-run

.\.venv\Scripts\python.exe backend\scripts\smoke_phase1_live.py --product document_ai --dry-run

.\.venv\Scripts\python.exe backend\scripts\smoke_phase1_live.py --product prism --dry-run
```

### Live Execution

The following commands call Sarvam APIs and may consume API credits.

They require `SARVAM_API_KEY` in the environment or in `backend/.env`.

Run Mayura or Document AI before Prism because Prism evaluates saved live evidence.

```powershell
.\.venv\Scripts\python.exe backend\scripts\smoke_phase1_live.py --product mayura --live

.\.venv\Scripts\python.exe backend\scripts\smoke_phase1_live.py --product document_ai --live

.\.venv\Scripts\python.exe backend\scripts\smoke_phase1_live.py --product prism --live --evidence outputs\phase1_integrations\live_smoke_mayura.json
```

### Smoke-Test Behavior

- Mayura performs two translation requests.
- Document AI performs Parse and Extract operations on the synthetic invoice.
- Prism performs two structured decisions.
- Existing result files are never overwritten.
- API responses containing errors are recorded as failed results.
- Requests that receive no response are reported but are not falsely recorded as completed live operations.
- The runner returns a nonzero exit code when an operation fails.

The Prism routing thresholds are uncalibrated placeholders and must not be interpreted as production decision thresholds.

## Running Phase 2 Live Smoke Tests

`backend/scripts/smoke_phase2_live.py`

The Phase 2 runner supports Token Factory and Dictate.

Without `--live`, the runner defaults to dry-run behavior.

### Dry Run

```powershell
.\.venv\Scripts\python.exe backend\scripts\smoke_phase2_live.py --product token_factory --dry-run

.\.venv\Scripts\python.exe backend\scripts\smoke_phase2_live.py --product dictate --dry-run
```

### Live Execution

The following commands make actual API requests and may consume API credits.

```powershell
.\.venv\Scripts\python.exe backend\scripts\smoke_phase2_live.py --product token_factory --live

.\.venv\Scripts\python.exe backend\scripts\smoke_phase2_live.py --product dictate --live
```

### Smoke-Test Behavior

- Token Factory discovers available models using the runtime model-listing API.
- The configured model list is used for completion requests.
- Each successful completion produces an evaluation record.
- Dictate transcribes the configured synthetic audio sample.
- Transcription output is evaluated using WER, CER, and numeric-preservation metrics.
- Existing result files are never overwritten.
- API responses containing errors are recorded as failed results.
- Requests that receive no response are reported but are not falsely recorded as completed live operations.

Live result files are saved under:

```text
outputs/
└── phase2_integrations/
    ├── live_smoke_token_factory.json
    └── live_smoke_dictate.json
```

These files are local artifacts and are excluded from Git.

## Month Names and Numeric Normalization

`backend/app/metrics/numeric.py`

The numeric evaluator supports month-name normalization for:

- Hindi (`hi-IN`)
- Bengali (`bn-IN`)
- Tamil (`ta-IN`)
- Telugu (`te-IN`)
- Marathi (`mr-IN`)
- Gujarati (`gu-IN`)
- Kannada (`kn-IN`)
- Malayalam (`ml-IN`)
- Punjabi (`pa-IN`)
- Odia (`od-IN`)
- English

For example:

`28 December` and `28 दिसंबर` can both normalize to `DATE:12-28`.

Important limitations:

- Native month names are recognized when the corresponding language is supplied.
- The original December aliases are recognized across languages.
- Some case endings are supported.
- Ambiguous numeric dates are not guessed.
- Extra spelling variants and case endings require native-speaker review.
- Native abbreviations and unlisted endings are not recognized.

The main spellings are based on Windows and Unicode CLDR locale data. Additional spelling variants are listed in `_MONTH_VARIANTS_TO_REVIEW`, and case endings are listed in `_MONTH_ENDINGS`.

## Dataset

`datasets/hindi_english_switch.jsonl`

Contains 24 reference benchmark samples.

Each line is a separate JSON record containing:

- Sample ID
- Input text
- Reference text
- Expected entities
- Category

The dataset covers Hindi, Devanagari, Hindi-English code-switching, names, organizations, dates, currency, decimals, and number sequences.

These are illustrative reference examples, not model outputs or reported evaluation results.

The multilingual pilot also uses a separate nine-language draft dataset. Those prompts are not all native-speaker verified and should not be treated as a fully validated multilingual benchmark corpus.

## Technology Stack

- Python 3.12
- FastAPI
- Streamlit
- Uvicorn
- Pydantic
- Sarvam `sarvamai` SDK
- Sarvam `sarvam-conv-ai-sdk` (Voice Agents)
- HTTPX
- Pandas
- Pytest

## Local Installation

**Requirements:** Python 3.12

From the repository root, create `.venv` only if it does not already exist, then install dependencies:

```powershell
if (-not (Test-Path .venv)) { python -m venv .venv }
.\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
```

The evaluation API and offline test suite do not require `SARVAM_API_KEY`.

To use optional model adapters or the benchmark runner, copy:

```text
backend\.env.example
```

to:

```text
backend\.env
```

Populate the required values locally:

- `SARVAM_API_KEY`
- `SARVAM_CHAT_MODEL` (optional, for chat adapter use)
- `SARVAM_BETA_TTS_MODEL` (for the isolated latest-TTS adapter)
- `SARVAM_VOICE_AGENT_*` (for Voice Agents; see Phase 3)

Never commit `.env` files or expose credentials, private model identifiers, or private preview URLs in source code, logs, or public documentation.

### Run the API

From the repository root:

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --reload
```

### Run the Dashboard

From the repository root:

```powershell
.\.venv\Scripts\python.exe -m streamlit run dashboard\app.py
```

## API Examples

### Health Check

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
```

### Evaluate a Text Pair

```powershell
$body = @{
    reference = "Kal meeting hai tomorrow"
    hypothesis = "Kal meeting hai tomorrow"
    expected_entities = @()
    predicted_entities = @()
} | ConvertTo-Json

Invoke-RestMethod -Uri http://127.0.0.1:8000/api/evaluate -Method Post -ContentType "application/json" -Body $body
```

Invalid request shapes, unknown fields, and `reference` or `hypothesis` values longer than 10,000 characters receive HTTP 422 validation responses.

The evaluation endpoint does not initialize model adapters or require API credentials.

## Frontend Evaluation Console (`frontend/`)

A standalone React + Vite + Tailwind CSS v3.4 web console that loads sanitized static evidence without requiring a running Python backend.

### Architecture & Static Evidence

- **Framework**: React 18, Vite 5, Tailwind CSS `^3.4`, PostCSS, Autoprefixer, and Lucide React icons.
- **Navigation**: React state-based top-level tabs (`Playground`, `Voice Lab`, `Beta Findings`) with no URL-path router, preventing SPA refresh 404s on static hosts.
- **Static evidence export**: `frontend/scripts/export_evidence.py` exports sanitized JSON records into `frontend/public/data/` (`summary.json`, `tts_shootout.json`, `multilingual_pilot.json`, `voice_agents_call.json`, `integrations.json`) and 37 curated WAV files (`8.16 MB` total, under the 20 MB budget) into `frontend/public/audio/`, stripping keys, tokens, signed URLs, and local filesystem paths, and labelling the early-access TTS model strictly as `sarvam-latest-tts` (**Sarvam's latest early-access TTS model**).
- **Evidence mode labels**: `LIVE`, `OFFLINE FIXTURE`, and `IMPORTED` are badged per record and in the top bar; `Voice Lab` shows `LIVE EVIDENCE`, while `Playground` and `Beta Findings` show `LIVE + OFFLINE FIXTURE`.

### UI Features

- **Playground & Integration Explorer**: Hero summary metrics (`10` languages, `1,219` reported offline tests, live/offline record counts), three featured scenario cards, and filterable cards for Mayura, Document AI (including extracted layout blocks), Prism, Token Factory (`sarvam-105b`), Dictate, Saaras, and Voice Agents.
- **Voice Lab**:
  - **Three-Way TTS Shootout**: Side-by-side audio studio cards for `bulbul:v3`, `bulbul:v4-flash`, and `sarvam-latest-tts` with prompt selector, playable WAVs, mean/median/p95 latency, CER, and WER.
  - **Multilingual Audio Explorer**: Filterable 9-language TTS pilot clips with audio playback, STT transcripts, and numeric F1.
  - **Voice Agents CALL Trace**: Saved synthetic `CALL`-mode session (`close_code: 1000`, `completion: server_disconnected`), horizontal 4.5 s leading-silence / speech / 0.5 s trailing-silence timeline, and `call_audio.*` event timestamps.
  - **Interactive Hindi Numeric Normalization**: Clickable `Raw Match (Before)` (`0.0`) vs `Normalized Match (After)` (`1.0`, `exact_match: True`) toggle highlighting `25 दिसंबर` ↔ `पच्चीस दिसंबर` and `1499 रुपये` ↔ `एक हज़ार चार सौ निन्यानवे रुपये`.
- **Beta Findings**: Evidence-backed summary of what worked, 6 engineering discoveries, 9 explicit limitations, and `LIVE`/`OFFLINE FIXTURE`/`IMPORTED` definitions.
- **Optional Add Sarvam Key**: In-memory-only modal (never persisted to `localStorage`, never logged, never transmitted).

### Local Setup

```powershell
cd frontend
npm install
npm run dev
```

Production build:

```powershell
cd frontend
npm run build
```

### Vercel Deployment (GitHub-Connected)

Because the repository root is Python and the frontend lives in `frontend/`, configure Vercel with:

- **Root Directory**: `frontend`
- **Install Command**: `npm install`
- **Build Command**: `npm run build`
- **Output Directory**: `dist`

## Testing

From the repository root:

```powershell
.\.venv\Scripts\python.exe -m pytest backend\tests -q
```

**1,219 offline tests reported passing** in the latest recorded full-suite verification.

Coverage includes:

- Deterministic evaluation metrics.
- Numeric and entity normalization.
- Month names across ten Indian languages.
- API validation and responses.
- Mocked Sarvam adapter behavior.
- Isolated latest-TTS adapter behavior.
- Three-way benchmark functionality.
- Repeated benchmark execution and aggregation.
- Multilingual compatibility checks.
- Phase 1 adapters and shared workflow.
- Phase 1 live smoke-test runner behavior.
- Token Factory and Dictate adapters.
- Phase 2 live smoke-test runner behavior.
- Voice Agents adapter and Phase 3 live smoke-test runner behavior.
- Dashboard sections and result-mode separation.
- JSONL dataset structure.

The offline tests use mocked adapters and do not make live model calls or consume model credits.

The live smoke tests described above are separate from the offline pytest suite.

## Security Notes

- Source files are intended to contain no API credentials or private preview URLs.
- `.env` and `.env.*` files are ignored by Git, with an example template retained.
- `outputs/` is Git-ignored and intended for local benchmark artifacts.
- Ignore rules do not protect files that are already tracked or force-added. Review staged changes before committing.
- Sarvam adapters sanitize error responses.
- HTTPX request logging is suppressed during benchmark execution.
- The latest TTS configuration is represented publicly only by the neutral alias `sarvam-latest-tts`.
- Private beta model identifiers and preview URLs must not appear in public documentation.
- The deterministic metrics and text-pair evaluation endpoint operate entirely offline.

## Current Implementation Status

### Implemented

- Deterministic text-pair evaluation metrics.
- 24-record Hindi-English reference dataset.
- Optional Sarvam chat adapter.
- Saaras speech-to-text adapter.
- Public Bulbul v3 and v4-flash TTS adapters.
- Isolated environment-configured latest-TTS adapter.
- Three-way TTS benchmark runner.
- Optional Saaras STT round-trip scoring.
- Configurable repeated benchmarking.
- Per-model and per-prompt aggregation.
- Median, mean, p95, minimum, and maximum latency reporting.
- JSON and CSV benchmark reports.
- Nine-language multilingual TTS pilot.
- Language and speaker compatibility audit.
- Numeric-preservation extensions and month-name normalization.
- Mayura translation adapter.
- Document AI Parse and Extract adapter.
- Sarvam Prism structured-decision adapter.
- Token Factory runtime model discovery and completion adapter.
- Dictate transcription adapter.
- Shared evaluation record schema.
- Phase 1 offline fixtures and gated live smoke-test runner.
- Phase 2 gated live smoke-test runner.
- Voice Agents adapter, gated live smoke-test runner and dashboard section (one synthetic live `call`-mode smoke session completed).
- Live smoke-test verification for Mayura, Document AI, and Prism.
- Live smoke-test verification for Token Factory and Dictate.
- Streamlit dashboard with separate LIVE and OFFLINE FIXTURE views.
- Standalone React + Vite + Tailwind CSS v3.4 evaluation console (`frontend/`) with sanitized static evidence and curated WAV playback.
- Phase 1 and Phase 2 integration dashboards.
- Audio and transcript exploration.
- FastAPI health and evaluation endpoints.
- 1,219 reported passing offline tests.

### Next Steps

- Expand the multilingual reference dataset with native-speaker-verified examples.
- Add broader language-specific transcription and translation benchmarks.
- Inspect audio for detected TTS-to-STT round-trip substitutions.
- Add duration-aware speech evaluation.
- Introduce subjective audio-quality assessment alongside automated metrics.
- Expand Token Factory evaluation across more models, prompts, and repeated runs.
- Evaluate Dictate using independently recorded human speech and longer audio samples.
- Extend Voice Agents evaluation beyond the verified synthetic `call`-mode smoke session to more conversations, and move on to the next Phase 3 integration.
- Extend structured evaluation to dubbing workflows.
- Calibrate Prism thresholds against labelled evaluation data.
- Expand document evaluation to more complex layouts, tables, and real-world document variations.
- Add persistent experiment history and reproducibility metadata.

---

**BhashaBench is built around one principle: multilingual AI should be evaluated across the details that matter, not hidden behind a single score.**

Built for the **Sarvam Year-End Hackathon 2026**.

`@SarvamAI` `@SarvamForDevs` `#SarvamYearEndHackathon`
