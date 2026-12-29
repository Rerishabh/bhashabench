# BhashaBench

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-18-61DAFB?logo=react&logoColor=black)
![Vite](https://img.shields.io/badge/Vite-5-646CFF?logo=vite&logoColor=white)
![Sarvam AI](https://img.shields.io/badge/Sarvam_AI-Integrations-6F42C1)
![pytest](https://img.shields.io/badge/pytest-offline_tests-0A9EDC?logo=pytest&logoColor=white)
![Benchmark](https://img.shields.io/badge/TTS_Configurations-3-2EA043)

**Making Indian-language AI measurable.**

**Live Evaluation Console:** [bhashabench.vercel.app](https://bhashabench.vercel.app/)  
**Source Code:** [github.com/Rerishabh/bhashabench](https://github.com/Rerishabh/bhashabench)

**Demo Video:** [Watch the BhashaBench Demo](https://youtu.be/OJ07n9KmQug)

[![BhashaBench Demo Video](https://img.youtube.com/vi/OJ07n9KmQug/maxresdefault.jpg)](https://www.youtube.com/watch?v=OJ07n9KmQug)

*Click the thumbnail to watch the complete BhashaBench demonstration on YouTube.*

**Sarvam Year-End Hackathon 2026**  
**Track:** Beta Testers  
**Category:** Multilingual AI Evaluation & Reliability Engineering

BhashaBench is an open-source, reproducible evaluation platform for Indian-language AI applications.

It combines deterministic evaluation metrics, isolated Sarvam AI integrations, multilingual speech experiments, numeric-preservation analysis, and interactive evidence exploration.

The objective is simple: make multilingual AI performance measurable beyond a single broad accuracy score.

## Table of Contents

- [Explore BhashaBench](#explore-bhashabench)
- [Problem Statement](#problem-statement)
- [Project Objectives](#project-objectives)
- [Core Features](#core-features)
- [Architecture](#architecture)
  - [Deterministic Evaluation Engine](#1-deterministic-evaluation-engine)
  - [Model Adapter Layer](#2-model-adapter-layer)
  - [Benchmark and Workflow Layer](#3-benchmark-and-workflow-layer)
  - [Shared Evaluation Records](#4-shared-evaluation-records)
  - [Visualization](#5-visualization)
- [Supported Evaluation Metrics](#supported-evaluation-metrics)
- [Three-Way TTS Benchmark](#three-way-tts-benchmark)
- [Multilingual TTS Pilot](#multilingual-tts-pilot)
- [Numeric Preservation](#numeric-preservation)
- [Sarvam AI Integrations](#sarvam-ai-integrations)
  - [Phase 1: Translation, Document AI, and Prism](#phase-1-translation-document-ai-and-prism)
  - [Phase 2: Token Factory and Dictate](#phase-2-token-factory-and-dictate)
  - [Phase 3: Voice Agents](#phase-3-voice-agents)
- [Integration Execution Modes](#integration-execution-modes)
- [Hosted React Evaluation Console](#hosted-react-evaluation-console)
- [Phase 3B: Content Studio](#phase-3b-content-studio)
- [Static Evidence Export](#static-evidence-export)
- [Repository Structure](#repository-structure)
- [Local Installation](#local-installation)
- [Environment Configuration](#environment-configuration)
- [Running the Benchmark](#running-the-benchmark)
- [API Reference](#api-reference)
- [Testing and Verification](#testing-and-verification)
- [Security and Data Handling](#security-and-data-handling)
- [Known Limitations](#known-limitations)
- [Roadmap](#roadmap)
- [Deployment](#deployment)
- [License and Contributions](#license-and-contributions)

## Explore BhashaBench

BhashaBench has two complementary ways to use it.

### 1. Explore the hosted evaluation console

**[Open BhashaBench](https://bhashabench.vercel.app/)**

The hosted website is a read-only evaluation and evidence explorer backed by curated static JSON records and WAV recordings.

No API key, account, backend server, or local installation is required.

You can:

- Compare Bulbul v3, Bulbul v4-flash, and Sarvam's latest early-access TTS model.
- Play saved speech samples and inspect latency, WER, and CER.
- Explore the nine-language multilingual TTS pilot.
- Inspect Voice Agents CALL-mode transcripts and event timelines.
- Compare raw and normalized Hindi number-word matching.
- Browse integration evidence and engineering findings.
- Prepare, validate, and export multilingual evaluation drafts through Content Studio.
- Review documented limitations before using Sarvam AI integrations in your own application.

The website does not make live Sarvam API requests. It displays previously generated and sanitized evidence.

### 2. Run your own evaluations

**[Clone the GitHub repository](https://github.com/Rerishabh/bhashabench)**

Developers can use the Python evaluation harness locally or in CI to evaluate their own prompts and workloads.

The recommended workflow is:

1. Clone the repository and install the Python dependencies.
2. Run offline tests and deterministic evaluators first.
3. Configure the required Sarvam credentials for integrations that need live API access.
4. Run the existing benchmark scripts or provide your own evaluation inputs.
5. Generate structured evaluation records and benchmark reports.
6. Optionally export your own evidence into the React frontend.

The hosted console and Python repository serve different purposes: one makes existing results easy to inspect, while the other makes the evaluation process reproducible.

---

## Problem Statement

Multilingual speech and language quality cannot be captured by a single metric.

A system can produce a plausible sentence while:

- Dropping an amount or changing a date.
- Altering a named entity.
- Mishandling Hindi-English code-switching.
- Producing different outputs across repeated requests.
- Introducing transcription errors that are hidden by an apparently fluent response.

These issues matter in applications such as banking, e-commerce, customer support, healthcare workflows, and conversational assistants.

BhashaBench evaluates these dimensions independently so developers can identify output discrepancies, investigate reliability issues, and make evidence-based comparisons.

## Project Objectives

- Build deterministic evaluation metrics that work independently of model providers.
- Evaluate speech and text outputs across Indian-language use cases.
- Measure numeric, currency, date, and entity preservation.
- Compare TTS configurations using repeatable prompts and latency measurements.
- Explore multilingual speech generation and transcription workflows.
- Integrate multiple Sarvam AI products through isolated adapters.
- Preserve execution provenance by separating live results, offline fixtures, and imported evidence.
- Make evaluation results accessible through a no-key hosted console.
- Allow developers to reuse the evaluation harness with their own prompts and workloads.

## Core Features

### Deterministic Evaluation

- Word Error Rate (WER).
- Character Error Rate (CER).
- Numeric multiset F1.
- Entity phrase multiset F1.
- Latin-versus-Devanagari script-distribution similarity.
- Numeric normalization for supported Indic digits, currencies, dates, and number expressions.
- Language-aware month-name normalization across ten Indian-language targets and English.
- Hindi number-word normalization for supported constructions.

### Speech Evaluation

- Saaras speech-to-text integration.
- Bulbul v3 and v4-flash text-to-speech integrations.
- Isolated adapter for Sarvam's latest early-access TTS model.
- Three-way TTS benchmarking.
- Optional STT round-trip evaluation.
- Repeated benchmark runs and latency aggregation.
- WAV audio generation and playback.

### Multilingual Evaluation

The evaluation framework targets ten Indian languages:

Hindi, Bengali, Tamil, Telugu, Marathi, Gujarati, Kannada, Malayalam, Punjabi, and Odia.

The multilingual audio pilot specifically tests the nine languages beyond Hindi.

### Sarvam Product Integrations

- Mayura translation.
- Document AI Parse and Extract.
- Sarvam Prism structured decisions.
- Token Factory runtime model discovery and completion evaluation.
- Dictate transcription.
- Voice Agents (Samvaad) conversational evaluation.

### Reproducibility and Evidence

- Shared `EvaluationRecord` schema.
- Explicit `live`, `offline_fixture`, and `imported` execution modes.
- JSON and CSV benchmark reports.
- Sanitized static evidence export.
- Offline tests for metrics, adapters, API validation, and integration workflows.

---

## Architecture

BhashaBench separates evaluation logic from provider-specific integrations and visualization.

```text
                     BhashaBench
                         |
           +--------------+--------------+
           |                             |
      Python Repository             Hosted Website
           |                             |
   +-------+--------+             React + Vite
   |                |                    |
Evaluation      Sarvam AI          Static Evidence
Engine          Adapters           JSON + WAV
   |                |                    |
   +-------+--------+                    |
           |                             |
    Benchmark Runners                    |
           |                             |
    EvaluationRecord                     |
           |                             |
     JSON / CSV Reports                  |
           |                             |
    Streamlit Dashboard                  |
                                        |
                               Explore & Audit
```

### 1. Deterministic Evaluation Engine

`backend/app/metrics/`

Contains pure Python evaluation functions.

Implemented metrics include:

- WER.
- CER.
- Numeric multiset F1.
- Entity phrase multiset F1.
- Script-distribution similarity.
- Extended numeric-preservation normalization.

The evaluation functions are independent of Sarvam API calls. They can be used with locally supplied reference and hypothesis text.

### 2. Model Adapter Layer

`backend/app/adapters/`

Provider integrations are isolated from the evaluation engine.

| Adapter | Purpose |
|---|---|
| `sarvam_llm.py` | Sarvam chat-completions integration |
| `sarvam_stt.py` | Saaras speech-to-text |
| `sarvam_tts.py` | Public Bulbul TTS models |
| `sarvam_beta_tts.py` | Environment-configured early-access TTS integration |
| `mayura_adapter.py` | Translation evaluation |
| `document_ai_adapter.py` | Document parsing and extraction |
| `prism_adapter.py` | Structured evaluation decisions |
| `token_factory_adapter.py` | Runtime model discovery and text evaluation |
| `dictate_adapter.py` | Speech transcription evaluation |
| `voice_agents_adapter.py` | Headless Voice Agents conversations |

The early-access TTS configuration is represented publicly by the neutral alias `sarvam-latest-tts`. Private model identifiers and preview URLs are not published.

### 3. Benchmark and Workflow Layer

`backend/scripts/`

Important scripts include:

| Script | Purpose |
|---|---|
| `benchmark_tts_3way.py` | Repeated three-configuration TTS benchmark |
| `pilot_multilingual_tts.py` | Nine-language TTS pilot |
| `audit_multilingual_compat.py` | Language and speaker compatibility checks |
| `evaluate_numeric_day5.py` | Numeric-preservation evaluation |
| `smoke_phase1_live.py` | Mayura, Document AI, and Prism smoke tests |
| `smoke_phase2_live.py` | Token Factory and Dictate smoke tests |
| `smoke_phase3_live.py` | Voice Agents smoke tests |

### 4. Shared Evaluation Records

`backend/app/metrics/schema.py`

The `EvaluationRecord` structure provides a common format for different integrations.

It includes:

- Product.
- Capability.
- Input identifier.
- Language.
- Evaluation type.
- Metrics.
- Status.
- Evidence path.
- Execution mode.

This allows different provider integrations to feed a consistent evaluation workflow.

### 5. Visualization

BhashaBench has two visualization interfaces:

- **React + Vite frontend:** The deployed evidence explorer.
- **Streamlit dashboard:** A local research dashboard for exploring benchmark outputs and integration records.

Both are separate from the deterministic evaluation engine.

---

## Supported Evaluation Metrics

| Metric | Method | Direction | Range |
|---|---|---|---|
| `wer` | Word Error Rate | Lower is better | `>= 0.0`, can exceed `1.0` |
| `cer` | Character Error Rate | Lower is better | `>= 0.0`, can exceed `1.0` |
| `numeric_accuracy` | Numeric multiset F1 | Higher is better | `[0.0, 1.0]` |
| `entity_accuracy` | Entity phrase multiset F1 | Higher is better | `[0.0, 1.0]` or `null` |
| `code_switch_accuracy` | Script-distribution similarity | Higher is better | `[0.0, 1.0]` |

Despite their names, `numeric_accuracy` and `entity_accuracy` are multiset F1 scores, not simple correct/total accuracy.

### Word Error Rate

WER uses word-level Levenshtein edit distance divided by the normalized reference word count.

It measures insertions, deletions, and substitutions.

WER can exceed `1.0` when the number of insertions is greater than the reference length.

### Character Error Rate

CER uses character-level Levenshtein edit distance divided by normalized reference characters after spaces are removed.

The current implementation is codepoint-based and is not fully grapheme-cluster-aware.

### Numeric Preservation

Numeric multiset F1 evaluates whether numerical information survives transcription or translation.

It considers:

- Missing values.
- Unexpected values.
- Repeated occurrences.
- Decimal normalization.
- Currency categories.
- Indic digits.
- Supported date expressions.
- Supported English and native-language number scales.

For example, supported representations can normalize to equivalent values:

```text
₹1,499
1499 रुपये
```

The evaluator preserves repeated occurrences rather than collapsing values into a set.

### Entity Preservation

Entity phrase F1 compares normalized full entity phrases.

A phrase must match as a complete phrase. Repeated occurrences remain significant.

If either entity list is omitted, the metric is `null`. Two explicitly empty lists score `1.0`.

### Script-Distribution Similarity

This metric compares Latin and Devanagari token proportions.

It is useful for identifying differences in script distribution, but it is not a semantic preservation metric or a complete language-switch detector.

Romanized Hindi is classified as Latin script and is not distinguished from English.

BhashaBench intentionally avoids combining these separate dimensions into one composite reliability score.

---

## Three-Way TTS Benchmark

`backend/scripts/benchmark_tts_3way.py`

The benchmark compares three TTS configurations using six fixed Hindi and Hindi-English code-mixed prompts.

### Evaluated Configurations

1. Bulbul v3.
2. Bulbul v4-flash.
3. Sarvam's latest early-access TTS model, represented by the public alias `sarvam-latest-tts`.

### Prompt Coverage

The six prompts cover:

- Hindi greeting.
- Hindi numbers and dates.
- Hindi conversation.
- Code-mixed greeting.
- Code-mixed numbers.
- Code-mixed conversation.

### Benchmark Capabilities

- TTS generation and WAV saving.
- Full-response latency measurement.
- Audio size and format recording.
- Optional Saaras STT round-trip evaluation.
- CER and WER calculation.
- Configurable repetitions using `--repeats`.
- Per-model and per-prompt aggregation.
- Minimum, median, mean, p95, and maximum latency.
- Dry-run configuration validation.
- JSON and CSV reports.
- Configurable output directory.

### Five-Repeat Benchmark Results

The recorded experiment completed 180 successful evaluations across three TTS configurations.

| Evaluation | Result |
|---|---:|
| TTS configurations | 3 |
| Prompts per configuration | 6 |
| Repetitions per prompt | 5 |
| TTS generations | 90/90 |
| STT evaluations | 90/90 |
| Total evaluations | 180 |
| Reported failures | 0 |

### Model Comparison

| Model | TTS Success | Median Latency | Mean Latency | p95 Latency | Maximum Latency | Mean CER | Mean WER |
|---|---:|---:|---:|---:|---:|---:|---:|
| `bulbul:v3` | 30/30 | 1,225.1 ms | 1,296.2 ms | 1,839.7 ms | 2,148.7 ms | 0.0250 | 0.0303 |
| `bulbul:v4-flash` | 30/30 | 891.0 ms | 1,003.4 ms | 1,655.1 ms | 3,296.1 ms | 0.0179 | 0.0256 |
| `sarvam-latest-tts` | 30/30 | 1,225.1 ms | 1,243.5 ms | 1,776.2 ms | 2,213.0 ms | 0.0196 | 0.0287 |

### Observations

- Bulbul v4-flash recorded the lowest median latency at 891.0 ms.
- Its median latency was approximately 27.3% lower than the other two configurations in this session.
- It also recorded the lowest mean latency, CER, and WER in this experiment.
- Its maximum observed latency was higher than the other configurations.
- Repeated round-trip evaluation exposed numeric-format discrepancies and occasional transcript substitutions.

### Interpretation Limitations

These results describe one benchmark session using six prompts and five repetitions per configuration and prompt.

They are not statistically conclusive model rankings or production latency guarantees.

In particular:

- p95 values are based on 30 observations per model.
- CER and WER measure the combined TTS-to-STT round trip.
- A transcript discrepancy does not independently prove that TTS generated incorrect speech.
- Audio file size is not a direct measure of speech quality.
- No subjective voice-quality ranking is claimed.
- Further repetitions and independent audio inspection are needed for stronger conclusions.

---

## Multilingual TTS Pilot

The multilingual pilot evaluates nine Indian languages beyond Hindi using Bulbul v3 and v4-flash.

### Languages Tested

| Language | Locale |
|---|---|
| Bengali | `bn-IN` |
| Tamil | `ta-IN` |
| Telugu | `te-IN` |
| Marathi | `mr-IN` |
| Gujarati | `gu-IN` |
| Kannada | `kn-IN` |
| Malayalam | `ml-IN` |
| Punjabi | `pa-IN` |
| Odia | `od-IN` |

Together with Hindi, the broader evaluation framework targets ten Indian languages.

### Recorded Pilot Results

| Model | Successful TTS Calls | Languages | Mean Latency |
|---|---:|---:|---:|
| Bulbul v3 | 9/9 | 9 | 1,578.28 ms |
| Bulbul v4-flash | 9/9 | 9 | 1,117.73 ms |
| **Total** | **18/18** | **9** | |

Both configurations generated audio successfully for all nine pilot languages.

In this particular run, v4-flash recorded approximately 29.2% lower mean latency than v3 and was faster in all nine language comparisons.

These are single-run observations, not repeated benchmark results or production latency guarantees.

### Pilot Limitations

- The multilingual reference prompts are draft examples.
- Not all prompts have been verified by native speakers.
- Raw CER and WER across different scripts are not directly comparable as equivalent measures of language quality.
- Transliteration, loanwords, punctuation, and number normalization can affect scores.
- Successful API responses demonstrate integration functionality, not human-validated speech quality.

---

## Numeric Preservation

`backend/app/metrics/numeric.py`

The numeric evaluator extends beyond Western digits and simple decimal extraction.

### Supported Normalization

- Supported Indic digits.
- Western and Indian comma grouping.
- Decimal normalization.
- Currency category normalization.
- Supported date formats.
- English number scales such as thousand, lakh, crore, million, and billion.
- Supported native-language scale words.
- Telugu spoken-number parsing for supported constructions.
- Language-aware month-name recognition.
- Hindi cardinal number words and supported date and currency expressions.

### Hindi Number-Word Normalization

The Voice Agents evaluation includes normalization for supported Hindi number expressions.

For example:

```text
पच्चीस दिसंबर
```

and:

```text
25 दिसंबर
```

can normalize to the same date representation.

Likewise:

```text
एक हज़ार चार सौ निन्यानवे रुपये
```

can normalize to:

```text
INR:1499
```

The normalization feature allows the evaluator to distinguish a surface-form difference from a numerical preservation error.

### Limitations

The parser is intentionally conservative.

It does not claim complete natural-language number understanding.

Known unsupported or incomplete constructions include:

- Some native-language hundreds and thousands expressions.
- Abbreviated scale words.
- Certain chained number-scale expressions.
- Ambiguous numeric dates.
- Hindi fractions such as `डेढ़`, `ढाई`, `सवा`, `साढ़े`, and `पौने`.
- Ordinals such as `पहला` and `तीसरा`.
- Some spoken decimal and negative-number expressions.
- Indefinite plural expressions such as `हजारों` and `लाखों`.

Native-language month variants and case endings also require further review.

---

## Sarvam AI Integrations

BhashaBench uses isolated adapters and a shared evaluation record structure.

Live API execution and offline testing are kept separate.

### Phase 1: Translation, Document AI, and Prism

#### Mayura

`backend/app/adapters/mayura_adapter.py`

Evaluates translation output for preservation of dates, amounts, and numerical information.

Recorded live smoke tests:

| Language | Result | Numeric F1 |
|---|---|---:|
| Hindi | Successful | 1.0000 |
| Tamil | Successful | 1.0000 |

Two translations completed successfully.

These results verify numeric preservation on the tested examples, not overall translation quality.

#### Document AI

`backend/app/adapters/document_ai_adapter.py`

Integrates asynchronous Parse and Extract operations.

Recorded testing used one synthetic, single-page invoice.

| Operation | Result |
|---|---|
| Parse | Completed |
| Extract | Completed |
| Pages | 1 |
| Parse blocks | 8 |
| Tables | 0 |
| Extraction F1 | 1.0000 |
| Date accuracy | 1.0000 |
| Amount accuracy | 1.0000 |

This verifies the basic asynchronous workflow on the test invoice. It does not establish performance across diverse real-world documents or complex table layouts.

#### Sarvam Prism

`backend/app/adapters/prism_adapter.py`

Integrates structured evaluation decisions that complement deterministic metrics.

Recorded live tests:

| Decision | Status | Result |
|---|---|---|
| `noul` | Completed | `auto_pass` |
| `score` | Completed | `auto_pass` |

The routing thresholds remain uncalibrated placeholders.

Returned probabilities are model outputs, not guaranteed correctness estimates. Successful decisions verify the integration and current routing logic, not calibrated decision quality.

### Phase 2: Token Factory and Dictate

#### Token Factory

`backend/app/adapters/token_factory_adapter.py`

Supports runtime model discovery and cross-model text evaluation.

The recorded model-discovery request returned 14 models.

A two-model, single-prompt experiment produced:

| Model | Latency | Numeric F1 |
|---|---:|---:|
| `sarvam-105b` | 3,905 ms | 1.0000 |
| `gemma4` | 795 ms | 1.0000 |

Both completions preserved the expected date and monetary amount.

This verifies model discovery, completion execution, and deterministic numeric evaluation. It is not a statistically robust comparison of general model quality.

#### Dictate

`backend/app/adapters/dictate_adapter.py`

Evaluates long-form speech transcription and compares the returned raw transcript with finished text.

Recorded live smoke test:

| Metric | Result |
|---|---:|
| Audio duration | 4.693 seconds |
| Latency | 1,360 ms |
| WER | 0.1538 |
| CER | 0.1071 |
| Numeric precision | 1.0000 |
| Numeric recall | 1.0000 |
| Numeric F1 | 1.0000 |

The test used a synthetic Bulbul v3-generated Hindi-English audio clip.

The raw transcript and finished text were identical. The numeric evaluator normalized the currency representation and preserved the expected date and amount.

This verifies the integration and evaluation workflow, not measurable text-cleanup improvement or real-world human-speech accuracy.

### Phase 3: Voice Agents

`backend/app/adapters/voice_agents_adapter.py`

Voice Agents integration evaluates whether an agent's reply preserves important numerical information from an input recording.

The adapter operates headlessly without requiring a microphone, speakers, or PyAudio.

The tested configuration uses CALL mode.

#### Recorded Live Session

One synthetic live CALL-mode session completed successfully.

The saved transcript pair was evaluated for:

- Date preservation.
- Currency preservation.
- Numeric precision.
- Numeric recall.
- Numeric F1.
- Exact numeric match.

After Hindi number-word normalization was added, the saved transcript pair received:

| Metric | Result |
|---|---:|
| Numeric precision | 1.0000 |
| Numeric recall | 1.0000 |
| Numeric F1 | 1.0000 |
| Exact numeric match | True |

**Important:** This score was obtained by locally re-scoring the saved transcript pair. It was not the result of a second live API call.

The session itself is one synthetic CALL-mode experiment, not evidence of production conversational reliability.

Voice Agents uses a separate credential, `SARVAM_VOICE_AGENT_API_KEY`, along with application and workspace configuration. It does not use `SARVAM_API_KEY`.

---

## Integration Execution Modes

BhashaBench distinguishes three sources of evidence.

| Mode | Meaning |
|---|---|
| `live` | Actual responses from provider APIs |
| `offline_fixture` | Synthetic or predefined results used to test the evaluation pipeline |
| `imported` | Results produced outside BhashaBench |

These modes are kept separate so that offline fixtures are not mistaken for live provider executions.

A successful API request also does not automatically mean that the resulting language output is correct.

---

## Hosted React Evaluation Console

**[Explore the live website](https://bhashabench.vercel.app/)**

The hosted frontend is a standalone React application that loads sanitized static evidence.

It does not require a Python backend or API credentials.

### Technology

- React 18.
- Vite 5.
- Tailwind CSS 3.4.
- PostCSS.
- Autoprefixer.
- Lucide React.

### Playground

The Playground provides:

- Project overview.
- Featured evaluation scenarios.
- Integration evidence explorer.
- Searchable and filterable saved evaluation records.
- Execution-mode and status indicators.

### Voice Lab

The Voice Lab provides:

**Three-Way TTS Shootout**

- Bulbul v3.
- Bulbul v4-flash.
- Sarvam's latest early-access TTS model.
- Saved WAV playback.
- Latency comparisons.
- CER and WER metrics.

**Multilingual Audio Explorer**

- Nine-language pilot recordings.
- Model and language filters.
- Audio playback.
- Associated transcripts and evaluation metrics.

**Voice Agents CALL Trace**

- Saved synthetic CALL-mode session.
- Four-stage audio timeline.
- Leading-silence and trailing-silence visualization.
- Event timestamps.
- User and agent transcripts.

**Hindi Number-Word Normalization**

- Raw versus normalized matching.
- Before-and-after comparison.
- Highlighted number and date expressions.

### Beta Findings

The Beta Findings section presents:

- Verified integration findings.
- Engineering discoveries.
- Methodological limitations.
- Evidence-mode definitions.

### Interactive UI

The website also includes:

- Dark and light themes.
- Theme persistence.
- Cursor-reactive waveform background.
- Responsive navigation.
- Language information modal.
- Footer navigation to the project and documentation.

---

## Phase 3B: Content Studio

Content Studio extends the React/Vite evaluation console with a workspace for preparing, validating, and exporting multilingual evaluation drafts.

It was implemented as a separate feature and subsequently merged into `main` through PR #6.

### Draft Management

Content Studio supports:

- Creating new evaluation drafts.
- Editing existing drafts.
- Deleting local drafts.
- Editing structured form fields.
- Working with raw JSON.
- Validating draft data before export.
- Previewing sanitized JSON.
- Downloading validated JSON files.

### Drafts vs. Evidence

BhashaBench distinguishes unreviewed drafts from existing evaluation evidence.

**Drafts:**

- Marked with `prompt_status: "draft"`.
- Marked with `native_reviewer_verified: false`.
- Use `status: "draft"`.
- Use `mode: "offline_fixture"`.
- Start with empty `metrics: {}`.
- Cannot claim live execution or invent evaluation scores.

**Evidence:**

- Existing evidence records remain read-only.
- Records can be filtered by language and capability.
- Existing evaluation metadata can be inspected.
- Draft editing does not modify the original published evidence.

### Validation

The Content Studio validates:

- Required fields, including `product`, `capability`, `input_id`, `language`, `evaluation_type`, `status`, `mode`, and `input`.
- Supported language codes.
- Expected-output requirements for applicable evaluation types.
- JSON structure.
- Draft provenance.
- Evaluation status and execution mode.

### Local Persistence

Drafts are stored in browser `localStorage` under:

```text
bhashabench-content-drafts
```

They remain local to the browser and are not synchronized with a server or GitHub repository.

### Export

Validated drafts can be previewed and downloaded as JSON.

The export process applies sanitization before generated data is downloaded.

Content Studio does not execute live Sarvam API requests or automatically promote drafts into verified live evidence.

### Implementation Files

| File | Responsibility |
|---|---|
| `frontend/src/components/ContentStudio.jsx` | Content Studio interface |
| `frontend/src/utils/contentStudio.js` | Draft management, validation, and browser-side sanitization |
| `frontend/scripts/test_content_studio.mjs` | JavaScript Content Studio tests |
| `backend/app/metrics/export_sanitizer.py` | Python export sanitization |
| `backend/tests/test_content_studio_security.py` | Security and sanitization tests |
| `frontend/scripts/export_evidence.py` | Static evidence export pipeline |

### Architecture & Limitations

- Content Studio runs client-side.
- It does not require browser-side API credentials.
- It does not make live Sarvam API calls.
- It does not expose backend write endpoints.
- Drafts are stored locally.
- Server-side persistence and automatic evidence promotion are intentionally unsupported.

---

## Static Evidence Export

`frontend/scripts/export_evidence.py`

The export script creates sanitized static JSON bundles and copies curated audio into:

```text
frontend/
├── public/
│   ├── data/
│   │   ├── summary.json
│   │   ├── tts_shootout.json
│   │   ├── multilingual_pilot.json
│   │   ├── voice_agents_call.json
│   │   └── integrations.json
│   │
│   └── audio/
│       ├── shootout/
│       ├── pilot/
│       └── voice_agents/
│
└── scripts/
    └── export_evidence.py
```

The published frontend includes curated WAV recordings.

The export process is designed to remove credentials, tokens, signed URLs, and local filesystem paths from public evidence.

The early-access TTS configuration is represented publicly using the neutral alias `sarvam-latest-tts`.

---

## Repository Structure

```text
bhashabench/
│
├── backend/
│   ├── app/
│   │   ├── adapters/
│   │   ├── metrics/
│   │   │   ├── schema.py
│   │   │   ├── numeric.py
│   │   │   └── export_sanitizer.py
│   │   ├── main.py
│   │   └── phase1_workflow.py
│   │
│   ├── scripts/
│   ├── tests/
│   │   └── test_content_studio_security.py
│   ├── requirements.txt
│   └── .env.example
│
├── dashboard/
│   └── app.py
│
├── datasets/
│   ├── hindi_english_switch.jsonl
│   ├── multilingual_9lang_pilot.jsonl
│   └── synthetic_dictate_hi_en.wav
│
├── frontend/
│   ├── public/
│   │   ├── audio/
│   │   └── data/
│   │
│   ├── scripts/
│   │   ├── export_evidence.py
│   │   └── test_content_studio.mjs
│   │
│   ├── src/
│   │   ├── components/
│   │   │   └── ContentStudio.jsx
│   │   ├── utils/
│   │   │   └── contentStudio.js
│   │   ├── App.jsx
│   │   ├── index.css
│   │   └── main.jsx
│   │
│   ├── index.html
│   ├── package.json
│   └── vite.config.js
│
├── outputs/                 # Local generated evidence; Git-ignored
├── .gitignore
└── README.md
```

---

## Local Installation

### Requirements

- Python 3.12.
- Node.js 24 or a compatible supported Node.js version.
- npm.
- Windows PowerShell, Linux, or macOS.

### 1. Clone the Repository

```powershell
git clone https://github.com/Rerishabh/bhashabench.git
cd bhashabench
```

### 2. Create the Python Environment

```powershell
python -m venv .venv
```

On Windows:

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
```

On Linux or macOS:

```bash
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r backend/requirements.txt
```

### 3. Run Offline Tests

From the repository root:

```powershell
.\.venv\Scripts\python.exe -m pytest backend\tests -q
```

The offline tests use mocked or predefined data where appropriate. They do not require live API credentials or consume model credits.

The exact collected test count should be confirmed against the current checkout before publishing a numeric test-count badge.

### 4. Run the FastAPI Evaluation API

From the repository root:

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --reload
```

The API runs at:

```text
http://127.0.0.1:8000
```

### 5. Run the Local Streamlit Dashboard

From the repository root:

```powershell
.\.venv\Scripts\python.exe -m streamlit run dashboard\app.py
```

### 6. Run the React Frontend

Open another terminal:

```powershell
cd frontend
npm install
npm run dev
```

Vite prints the local development URL in the terminal.

Create a production build with:

```powershell
npm run build
```

The frontend can be explored without starting the Python backend because it uses the exported static evidence bundles.

---

## Environment Configuration

Offline evaluation does not require a Sarvam API key.

Live provider integrations require credentials and configuration appropriate to the product being used.

Copy the example environment file:

```powershell
Copy-Item backend\.env.example backend\.env
```

Configure the required values locally.

### General Sarvam Integrations

Most Sarvam integrations use:

```text
SARVAM_API_KEY
```

Optional model configuration may include:

```text
SARVAM_CHAT_MODEL
```

The isolated early-access TTS adapter also uses its local environment configuration and a configured speaker.

Do not publish private model identifiers, private preview URLs, or credential values.

### Voice Agents

Voice Agents requires a separate credential:

```text
SARVAM_VOICE_AGENT_API_KEY
SARVAM_VOICE_AGENT_ORG_ID
SARVAM_VOICE_AGENT_WORKSPACE_ID
SARVAM_VOICE_AGENT_APP_ID
```

Optional settings include:

```text
SARVAM_VOICE_AGENT_VERSION
SARVAM_VOICE_AGENT_INTERACTION_TYPE
```

The tested application configuration supports CALL mode. An application must support the selected interaction type.

Voice Agents does not fall back to `SARVAM_API_KEY`.

**Security:** Never commit `.env` files or share API credentials. Keep credentials in local environment configuration or an appropriate secret manager.

---

## Running the Benchmark

Run the following commands from the repository root.

### Three-Way TTS Benchmark

Validate the configuration without making API calls:

```powershell
.\.venv\Scripts\python.exe backend\scripts\benchmark_tts_3way.py --dry-run --beta-speaker YOUR_CONFIGURED_SPEAKER
```

Run the benchmark with Saaras STT round-trip evaluation:

```powershell
.\.venv\Scripts\python.exe backend\scripts\benchmark_tts_3way.py --with-stt --beta-speaker YOUR_CONFIGURED_SPEAKER
```

Run five repetitions:

```powershell
.\.venv\Scripts\python.exe backend\scripts\benchmark_tts_3way.py `
  --with-stt `
  --repeats 5 `
  --beta-speaker YOUR_CONFIGURED_SPEAKER `
  --output-dir outputs\tts_benchmark_3way_r5
```

Live execution may consume API credits.

### Phase 1 Smoke Tests

Dry-run commands:

```powershell
.\.venv\Scripts\python.exe backend\scripts\smoke_phase1_live.py --product mayura --dry-run

.\.venv\Scripts\python.exe backend\scripts\smoke_phase1_live.py --product document_ai --dry-run

.\.venv\Scripts\python.exe backend\scripts\smoke_phase1_live.py --product prism --dry-run
```

Live commands:

```powershell
.\.venv\Scripts\python.exe backend\scripts\smoke_phase1_live.py --product mayura --live

.\.venv\Scripts\python.exe backend\scripts\smoke_phase1_live.py --product document_ai --live

.\.venv\Scripts\python.exe backend\scripts\smoke_phase1_live.py --product prism --live --evidence outputs\phase1_integrations\live_smoke_mayura.json
```

These commands make real API requests and may consume credits.

### Phase 2 Smoke Tests

Dry runs:

```powershell
.\.venv\Scripts\python.exe backend\scripts\smoke_phase2_live.py --product token_factory --dry-run

.\.venv\Scripts\python.exe backend\scripts\smoke_phase2_live.py --product dictate --dry-run
```

Live execution:

```powershell
.\.venv\Scripts\python.exe backend\scripts\smoke_phase2_live.py --product token_factory --live

.\.venv\Scripts\python.exe backend\scripts\smoke_phase2_live.py --product dictate --live
```

### Phase 3 Voice Agents Smoke Test

Dry run:

```powershell
.\.venv\Scripts\python.exe backend\scripts\smoke_phase3_live.py --product voice_agents
```

Live execution:

```powershell
.\.venv\Scripts\python.exe backend\scripts\smoke_phase3_live.py --product voice_agents --live
```

The live command starts a real Voice Agents interaction and may consume credits.

---

## API Reference

The FastAPI service exposes a lightweight deterministic text-pair evaluation API.

### Health Check

```http
GET /health
```

Example:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
```

### Evaluate a Text Pair

```http
POST /api/evaluate
```

Example PowerShell request:

```powershell
$body = @{
    reference = "Kal meeting hai tomorrow"
    hypothesis = "Kal meeting hai tomorrow"
    expected_entities = @()
    predicted_entities = @()
} | ConvertTo-Json

Invoke-RestMethod `
  -Uri http://127.0.0.1:8000/api/evaluate `
  -Method Post `
  -ContentType "application/json" `
  -Body $body
```

The endpoint returns deterministic evaluation metrics for the supplied text pair.

It does not initialize model adapters or require API credentials.

Request validation rejects unknown fields and text values longer than 10,000 characters.

---

## Testing and Verification

BhashaBench uses offline tests, integration tests, and live smoke tests to evaluate different parts of the platform.

### Backend Testing

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest backend\tests -q
```

Coverage areas include:

- Deterministic evaluation metrics.
- Numeric and entity normalization.
- Month-name normalization.
- API validation and responses.
- Mocked Sarvam adapter behavior.
- TTS benchmark functionality.
- Repeated benchmark execution and aggregation.
- Multilingual compatibility checks.
- Phase 1 integrations and workflows.
- Phase 2 integrations.
- Voice Agents adapter and smoke-test behavior.
- Dashboard sections and execution-mode separation.
- Dataset structure.
- Export sanitization and security behavior.

### Content Studio Testing

The Content Studio has a dedicated JavaScript test script:

```powershell
cd frontend
node scripts/test_content_studio.mjs
```

This covers the browser-side Content Studio utilities and related validation behavior.

### Frontend Production Build

From the frontend directory:

```powershell
npm run build
```

### Verification Notes

- Offline pytest tests and live provider smoke tests are separate.
- Live smoke tests may consume API credits.
- A successful production build does not establish that every browser interaction has been visually verified.
- Browser-level visual verification should be performed separately across the relevant UI states.
- The exact current pytest collection count should be confirmed before adding a numeric test badge.

Test results should be interpreted according to the specific environment and execution mode in which they were produced.

---

## Security and Data Handling

BhashaBench separates public evidence from local execution credentials.

### Credential Isolation

- The hosted frontend does not make live Sarvam API requests.
- The hosted frontend does not require users to enter an API key.
- Credentials are configured locally for integrations that require live execution.
- Voice Agents credentials are separate from general Sarvam credentials.
- `.env` files must not be committed or published.

### Static Evidence Protection

- Static JSON and WAV files are curated exports.
- Credentials, signed URLs, and local filesystem paths must not be included in public evidence.
- Generated outputs and live integration evidence are kept in local output directories.
- The early-access TTS configuration is represented publicly only by `sarvam-latest-tts`.

### Export Sanitization

The Python export sanitizer is located at:

`backend/app/metrics/export_sanitizer.py`

The browser-side sanitizer is implemented in:

`frontend/src/utils/contentStudio.js`

The sanitization workflow is designed to detect and remove sensitive values, including:

- Presigned S3 URLs and `X-Amz-*` parameters.
- AWS temporary credentials and access-key patterns.
- API keys.
- Bearer tokens.
- Environment secret patterns.
- Local user filesystem paths.

The goal is to prevent sensitive execution details from leaking into downloadable or published evidence.

### Content Studio Data Handling

- Drafts are stored in browser `localStorage`.
- Drafts are not synchronized with a server.
- Drafts remain distinct from verified evaluation evidence.
- Exported drafts pass through sanitization.
- Content Studio does not execute live Sarvam API requests.
- Drafts cannot automatically become verified live evidence.

The hosted console is intended for exploring published evidence, not submitting private user data or running arbitrary live API requests.

---

## Known Limitations

BhashaBench is an experimental evaluation platform, not a production certification system.

Important limitations include:

1. **Reference quality:** Multilingual pilot prompts are draft examples and require broader native-speaker review.
2. **WER and CER:** Surface-level text metrics can penalize valid differences in transliteration, punctuation, number formatting, and script conventions.
3. **Numeric parsing:** Natural-language number normalization does not support every language construction, abbreviation, fraction, or scale combination.
4. **Script similarity:** The script-distribution metric is not a semantic language-switch detector.
5. **TTS benchmarking:** The recorded three-way comparison uses a limited prompt set and one benchmark session.
6. **Round-trip evaluation:** TTS-to-STT errors cannot automatically be attributed to the TTS model.
7. **Multilingual pilot:** The nine-language pilot uses draft prompts and single-run observations.
8. **Document AI:** The recorded extraction experiment uses one synthetic invoice and does not establish performance on complex real-world documents.
9. **Prism:** Routing thresholds are placeholders and are not calibrated against a labelled evaluation dataset.
10. **Token Factory:** The recorded model comparison uses a single prompt and is not a general model-quality ranking.
11. **Dictate:** The recorded sample is synthetic model-generated audio, not independently recorded human speech.
12. **Voice Agents:** The live CALL-mode evaluation is based on one synthetic session. The offline re-score is not a second live execution.
13. **Content Studio:** Drafts are stored in browser `localStorage` and are not synchronized across browsers or devices.
14. **Browser verification:** Production builds and automated tests do not replace complete manual visual and interaction testing.

Results should be interpreted within the scope of their underlying evidence.

---

## Roadmap

Potential future improvements include:

- Expand multilingual datasets with native-speaker-verified examples.
- Add broader language-specific transcription and translation benchmarks.
- Inspect audio for detected TTS-to-STT substitutions.
- Add duration-aware speech evaluation.
- Introduce subjective audio-quality assessment alongside automated metrics.
- Expand Token Factory evaluation across more prompts and repeated runs.
- Evaluate Dictate with independently recorded human speech.
- Extend Voice Agents evaluation to more conversations and interaction configurations.
- Expand document evaluation to complex layouts and tables.
- Calibrate Prism thresholds against labelled evaluation data.
- Add experiment history and richer reproducibility metadata.
- Improve language-specific numeric and entity normalization.
- Explore optional persistence for Content Studio drafts without compromising evidence provenance.
- Expand browser-level visual and interaction verification.

---

## Deployment

The public React frontend is deployed on Vercel.

**Live Website:** [https://bhashabench.vercel.app/](https://bhashabench.vercel.app/)

To deploy your own instance:

1. Import the GitHub repository into Vercel.
2. Set the Root Directory to `frontend`.
3. Select the Vite framework preset.
4. Set the build command to `npm run build`.
5. Set the output directory to `dist`.

No Sarvam API environment variables are required for the static evidence frontend.

The Python evaluation harness runs separately and requires local configuration for live provider integrations.

---

## License and Contributions

BhashaBench is developed as an open-source evaluation project.

Before reusing or redistributing the repository, check the license included in the source repository.

Contributions that improve deterministic evaluation, multilingual reference quality, reproducibility, security, and methodological transparency are welcome.

---

**BhashaBench is built around one principle: multilingual AI should be evaluated across the details that matter, not hidden behind a single score.**

**Explore the evidence:** [bhashabench.vercel.app](https://bhashabench.vercel.app/)  
**Run your own evaluations:** [github.com/Rerishabh/bhashabench](https://github.com/Rerishabh/bhashabench)

Built for the **Sarvam Year-End Hackathon 2026**.

`@SarvamAI` `@SarvamForDevs` `#SarvamYearEndHackathon`
