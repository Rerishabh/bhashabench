# BhashaBench

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white)
![Sarvam AI](https://img.shields.io/badge/Sarvam_AI-Bulbul_%7C_Saaras-6F42C1)
![pytest](https://img.shields.io/badge/pytest-963_passed-0A9EDC?logo=pytest&logoColor=white)
![Hackathon](https://img.shields.io/badge/Sarvam_Hackathon-Beta_Testers-1F6FEB)
![Benchmark](https://img.shields.io/badge/Benchmark-3_TTS_Models-2EA043)
![Evaluations](https://img.shields.io/badge/Evaluations-180_Successful-8957E5)

**Making Indian-language AI measurable.**

**Sarvam Year-End Hackathon 2026**  
**Track:** Beta Testers  
**Category:** Multilingual AI Evaluation & Reliability Engineering

BhashaBench is a reproducible multilingual AI evaluation platform focused on Indian-language applications.

It combines an offline, deterministic evaluation engine with isolated Sarvam AI adapters, Hindi and Hindi-English reference samples, speech-generation benchmarking, and independent quality metrics.

Its goal is to make multilingual AI performance measurable beyond a single broad accuracy score.

## Problem Statement

Transcription and speech quality cannot be captured by a single metric.

A system can produce a plausible sentence while dropping a number, changing an entity, mishandling a Hindi-English language switch, or producing inconsistent results across repeated requests.

BhashaBench evaluates these dimensions independently so developers can identify where model outputs differ, investigate reliability issues, and make evidence-based comparisons.

## Core Features

- Pure Python Word Error Rate (WER) and Character Error Rate (CER) with Unicode-aware normalization.
- Numeric and entity multiset F1 scores that penalize missing and extra occurrences.
- Latin/Devanagari script-distribution similarity for code-switch analysis.
- A 24-record Hindi-English reference dataset covering names, organizations, dates, currency, decimals, and number sequences.
- Isolated Sarvam AI adapters for chat, speech-to-text, and text-to-speech.
- Support for public Bulbul v3 and v4-flash TTS models.
- An isolated, environment-configured adapter for Sarvam's latest TTS model.
- Three-way TTS benchmark runner with optional Saaras speech-to-text round-trip evaluation.
- Configurable repeated benchmark runs with per-model and per-prompt statistics.
- Median, mean, p95, minimum, and maximum latency analysis.
- JSON and CSV benchmark reports.
- FastAPI health and evaluation endpoints that work without model credentials.
- Offline automated tests for metrics, API validation, adapters, and benchmark functionality.

## Architecture

BhashaBench separates evaluation, model integration, and benchmark execution.

### 1. Deterministic Evaluation Engine

`backend/app/metrics/evaluator.py`

Contains pure Python evaluation functions. Scores are reproducible and do not require internet access, a database, or model access.

### 2. Model Adapter Layer

`backend/app/adapters/`

Contains isolated integrations:

- `sarvam_llm.py` — optional Sarvam chat-completions integration.
- `sarvam_stt.py` — Saaras speech-to-text integration.
- `sarvam_tts.py` — public Bulbul TTS integration (`bulbul:v3`, `bulbul:v4-flash`).
- `sarvam_beta_tts.py` — environment-configured integration for Sarvam's latest TTS model, represented publicly by the neutral alias `sarvam-latest-tts`.

These adapters remain separate from the deterministic evaluation engine. The text-pair evaluation endpoint does not initialize them.

### 3. Benchmark Runner and API Layer

- `backend/app/main.py` — FastAPI health and text-pair evaluation endpoints.
- `backend/scripts/benchmark_tts_3way.py` — three-way TTS benchmarking with optional Saaras STT round-trip scoring.

Generated audio and benchmark reports are stored under `outputs/`, which is excluded from Git.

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

Multiset F1 over integer and decimal occurrences, compared exactly without rounding.

- Repeated values remain significant.
- Missing and extra numbers reduce the score.
- Leading and trailing zeroes are canonicalized (`3.50` equals `3.5`).
- Valid Western and Indian comma grouping is treated as thousands grouping (`1,000` = 1000; `₹1,50,000` = 150000).
- Otherwise, a single comma is treated as a decimal comma (`1,5` = 1.5).
- Other comma-joined digits are treated as separate numbers.
- Hyphenated phone numbers are read as separate numbers.
- Spelled-out numbers and digits directly followed by letters are not extracted.
- Two texts containing no numbers score 1.

**Entity Accuracy**

Multiset F1 over normalized full entity phrases.

- A phrase matches only as a complete phrase.
- Repeated occurrences remain significant.
- The score is `null` if either entity list is omitted.
- Both explicitly empty lists score 1.

**Code-Switch Accuracy**

Measures Latin versus Devanagari script-distribution similarity using one minus the total-variation distance between token proportions.

This is not semantic preservation. Two texts with the same script distribution can score highly despite different meanings. Romanized Hindi counts as Latin script and is not distinguished from English.

Unsupported-script-only inputs have no recognized distribution. They match one another but score zero against supported-script text.

`evaluate_pair()` returns all five metrics independently. BhashaBench intentionally avoids hiding these dimensions inside a single composite reliability score.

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

## Phase 1 Integrations

Three more Sarvam products feed one shared record format, `EvaluationRecord` in `backend/app/metrics/schema.py`:

- **Mayura** (`mayura_adapter.py`): translation, checked for preserved dates, amounts and numbers.
- **Document AI** (`document_ai_adapter.py`): Parse and Extract jobs, with extracted fields scored against known values.
- **Prism** (`prism_adapter.py`): a second opinion on saved results. It never replaces the deterministic checks.

**Status:** these adapters were built and tested offline, against synthetic responses. No live result is claimed here. Live verification has to be run and reported separately for each product.

### Record Modes

| Mode | Meaning |
| --- | --- |
| `live` | A real response from the Sarvam API |
| `offline_fixture` | An invented response, used to test the pipeline. It says nothing about model quality |
| `imported` | A result produced outside BhashaBench |

The dashboard shows the modes separately.

### Month Names

`backend/app/metrics/numeric.py` reads all twelve month names in Hindi (`hi-IN`), Bengali (`bn-IN`), Tamil (`ta-IN`), Telugu (`te-IN`), Marathi (`mr-IN`), Gujarati (`gu-IN`), Kannada (`kn-IN`), Malayalam (`ml-IN`), Punjabi (`pa-IN`) and Odia (`od-IN`), as well as English. `28 December` and `28 दिसंबर` both become `DATE:12-28`.

- Native names are read only when their language is given. The original December names of nine languages are the exception and are always read.
- Names must be whole words, apart from a short list of case endings after the day.
- Ambiguous numeric dates such as `03/04/2026` are not guessed.
- The main spellings come from Windows and Unicode CLDR locale data. The extra spelling variants and the case endings do not, and need native-speaker review. They are listed in `_MONTH_VARIANTS_TO_REVIEW` and `_MONTH_ENDINGS`.

### Live Smoke Tests

`backend/scripts/smoke_phase1_live.py` makes the smallest useful live check of one product. Without `--live` it is a dry run: it shows the plan, makes no API calls, reads no `.env` file and writes nothing. From the repository root:

```powershell
.\.venv\Scripts\python.exe backend\scripts\smoke_phase1_live.py --product mayura --dry-run
.\.venv\Scripts\python.exe backend\scripts\smoke_phase1_live.py --product document_ai --dry-run
.\.venv\Scripts\python.exe backend\scripts\smoke_phase1_live.py --product prism --dry-run
```

The commands below **call the Sarvam API and use credits**. They need `SARVAM_API_KEY` in the environment or in `backend/.env`. Prism judges a saved live result, so run Mayura or Document AI first:

```powershell
.\.venv\Scripts\python.exe backend\scripts\smoke_phase1_live.py --product mayura --live
.\.venv\Scripts\python.exe backend\scripts\smoke_phase1_live.py --product document_ai --live
.\.venv\Scripts\python.exe backend\scripts\smoke_phase1_live.py --product prism --live --evidence outputs\phase1_integrations\live_smoke_mayura.json
```

- **Calls:** two translations, two document jobs on the synthetic `datasets/synthetic_invoice.png`, or two Prism decisions.
- **Output:** `outputs/phase1_integrations/live_smoke_<product>.json`, with texts and request details in `evidence/live_smoke_<product>/`. Existing results are never overwritten.
- **Failures:** a call that Sarvam answered with an error is saved as failed. A call without any answer is only printed.
- **Exit code:** 0 if every operation completed, 1 if one did not, 2 if the run did not start.
- **Scores:** numeric F1 covers dates and numbers only and does not show that a translation is good.
- **Prism routes:** the thresholds (pass at 0.9, fail at 0.1) are uncalibrated placeholders, and Prism's probabilities do not guarantee correctness.

## Dataset

`datasets/hindi_english_switch.jsonl`

Contains 24 reference benchmark samples. Each line is a separate JSON record containing:

- Sample ID
- Input text
- Reference text
- Expected entities
- Category

The dataset covers Hindi, Devanagari, Hindi-English code-switching, names, organizations, dates, currency, decimals, and number sequences.

These are illustrative reference examples, not model outputs or reported evaluation results.

## Technology Stack

- Python 3.12
- FastAPI
- Uvicorn
- Pydantic
- Sarvam `sarvamai` SDK
- HTTPX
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

Never commit `.env` files or expose credentials, private model identifiers, or private preview URLs in source code, logs, or public documentation.

### Run the API

From the repository root:

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --reload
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

## Testing

From the `backend` directory in PowerShell:

```powershell
$env:PYTHONPATH = "."
..\.venv\Scripts\python.exe -m pytest -v
```

**963 offline tests reported passing**, covering:

- Deterministic evaluation metrics.
- API validation and responses.
- Mocked Sarvam adapter behavior.
- Isolated latest-TTS adapter behavior.
- Three-way benchmark runner functionality.
- Repeated benchmark execution and aggregation.
- Numeric normalization, including month names in ten Indian languages.
- Phase 1 adapters, workflow, dashboard section and smoke-test runner.
- JSONL dataset structure.

The offline tests use mocked adapters and do not make live model calls or consume model credits.

## Security Notes

- Source files are intended to contain no API credentials or private preview URLs.
- `.env` and `.env.*` files are ignored by Git, with an example template retained.
- `outputs/` is Git-ignored and intended for local benchmark artifacts.
- Ignore rules do not protect files that are already tracked or force-added. Review staged changes before committing.
- Sarvam adapters sanitize error responses.
- HTTPX request logging is suppressed during benchmark execution.
- The latest TTS configuration is represented publicly only by the neutral alias `sarvam-latest-tts`.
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
- FastAPI health and evaluation endpoints.
- Mayura, Document AI and Prism adapters with shared evaluation records, tested offline only.
- Smoke-test runner for those three products, dry run by default.
- 963 reported passing offline tests.

### Next Steps

- Validate speech-generation and recognition support across additional Indian languages.
- Expand the reference dataset beyond Hindi and Hindi-English code-switching.
- Build a multilingual benchmark suite with language-specific reference samples.
- Inspect audio for the detected round-trip substitutions.
- Add duration-aware speech evaluation.
- Introduce subjective audio-quality assessment alongside automated metrics.
- Build a Streamlit dashboard for benchmark exploration and model comparison.
- Add persistent experiment history and reproducibility metadata.

---

**BhashaBench is built around one principle: multilingual AI should be evaluated across the details that matter, not hidden behind a single score.**

Built for the **Sarvam Year-End Hackathon 2026**.

`@SarvamAI` `@SarvamForDevs` `#SarvamYearEndHackathon`
