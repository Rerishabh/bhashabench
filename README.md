# BhashaBench
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white)
![Sarvam AI](https://img.shields.io/badge/Sarvam_AI-Bulbul_%7C_Saaras-6F42C1)
![pytest](https://img.shields.io/badge/pytest-210_passed-0A9EDC?logo=pytest&logoColor=white)
![Hackathon](https://img.shields.io/badge/Sarvam_Hackathon-Beta_Testers-1F6FEB)
![Benchmark](https://img.shields.io/badge/Benchmark-3_TTS_%7C_18_TTS_%2B_18_STT-2EA043)
![Median Latency](https://img.shields.io/badge/Median_Latency-1.74s_(v4--flash)-007EC6)
![CER / WER](https://img.shields.io/badge/Round--Trip_CER%2FWER-1.79%25_%2F_2.56%25-8957E5)


**Making Indian-language AI measurable.**

**Sarvam Year-End Hackathon 2026**  
**Track:** Beta Testers  
**Category:** Multilingual AI Evaluation & Reliability Engineering



BhashaBench is a reproducible multilingual AI evaluation platform focused on Indian-language applications. It combines an offline, deterministic evaluation engine with isolated Sarvam AI adapters, Hindi and Hindi-English reference samples, speech-generation benchmarking, and independent quality metrics.

Its goal is to make multilingual AI performance measurable beyond a single broad accuracy score.

## Problem Statement

Transcription and speech quality cannot be captured by a single metric. A system can produce a plausible sentence while dropping a number, changing an entity, or mishandling a Hindi-English language switch.

BhashaBench evaluates these dimensions independently so developers can identify where model outputs differ, investigate reliability issues, and make evidence-based comparisons.

## Core Features

- Pure Python Word Error Rate (WER) and Character Error Rate (CER) with Unicode-aware normalization.
- Numeric and entity multiset F1 scores that penalize missing and extra occurrences.
- Latin/Devanagari script-distribution similarity for code-switch analysis.
- A 24-record Hindi-English reference dataset covering names, organizations, dates, currency, decimals, and number sequences.
- Isolated Sarvam AI adapters for chat, speech-to-text, and text-to-speech.
- Support for public Bulbul v3 and v4-flash TTS models.
- An isolated, environment-configured adapter for Sarvam's latest TTS model.
- A three-way TTS benchmark runner with optional Saaras speech-to-text round-trip evaluation.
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

Evaluated configurations:

1. **Bulbul v3**
2. **Bulbul v4-flash**
3. **Sarvam's latest TTS model**, represented by the public alias `sarvam-latest-tts`

The six prompts cover:

- Hindi greeting
- Hindi numbers and dates
- Hindi conversation
- Code-mixed greeting
- Code-mixed numbers
- Code-mixed conversation

The runner supports:

- TTS generation and audio saving.
- Full-response latency measurement.
- Audio size and format recording.
- Sanitized request metadata.
- Optional Saaras STT round-trip evaluation.
- CER and WER calculation against reference text.
- Dry-run configuration validation without API calls.
- JSON and CSV benchmark reports.

### Preliminary Benchmark Results

**Initial single-run snapshot: 18/18 successful TTS generations and 18/18 successful STT round trips, with zero reported warnings.**

| Model | Success | Median Latency | Mean Latency | Mean Audio Size | STT Samples | Mean CER | Mean WER |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bulbul:v3` | 6/6 | 3,661.0 ms | 5,636.9 ms | 148,690.3 B | 6 | 0.0258 | 0.0360 |
| `bulbul:v4-flash` | 6/6 | 1,744.2 ms | 4,354.4 ms | 168,212 B | 6 | 0.0179 | 0.0256 |
| `sarvam-latest-tts` | 6/6 | 1,870.7 ms | 8,437.4 ms | 187,616 B | 6 | 0.0179 | 0.0256 |

*These are preliminary observations from one run over six prompts, not statistically conclusive model rankings. Latency is full-response wall-clock time. CER and WER measure the TTS-to-STT round trip and can include speech-recognition and number-formatting effects.*

### Notable Observations

**1. Latency differences**

Bulbul v4-flash recorded the lowest median latency in this initial run at 1.74 seconds. The latest TTS configuration recorded 1.87 seconds, while Bulbul v3 recorded 3.66 seconds.

**2. Conversational prompt latency spikes**

Longer conversational prompts produced substantial latency spikes across all three configurations:

| Prompt | Bulbul v3 | Bulbul v4-flash | Latest TTS |
| --- | ---: | ---: | ---: |
| `mix_conversation` | 12.35 s | 18.72 s | 29.78 s |

This highlights the importance of measuring latency across different prompt lengths and content types.

**3. Round-trip scoring**

Bulbul v4-flash and the latest TTS configuration tied in the initial aggregate round-trip scores:

- CER: 0.0179
- WER: 0.0256

**4. Numeric prompt investigation**

All three configurations produced identical CER and WER on the `mix_numbers` prompt:

- CER: 0.1071
- WER: 0.1538

This suggests a potential shared STT or number-normalization issue worth investigating. It does not independently establish that the TTS outputs had identical pronunciation errors.

**5. Consistent results on several prompts**

Four of the six prompts achieved zero CER and WER across all three configurations.

### Running the Benchmark

Run these commands from the `backend` directory in Windows PowerShell.

The benchmark requires `SARVAM_API_KEY` and the environment-configured beta model setting in `backend/.env`. The beta speaker can be supplied through the command line.

Validate configuration without making API calls:

```powershell
..\.venv\Scripts\python.exe scripts\benchmark_tts_3way.py --dry-run --beta-speaker aparna_hi_customer
```

Run the live benchmark with Saaras STT round-trip scoring:

```powershell
..\.venv\Scripts\python.exe scripts\benchmark_tts_3way.py --with-stt --beta-speaker aparna_hi_customer
```

The live run performs up to 18 TTS generations and 18 STT calls.

Generated files:

```text
outputs/
└── tts_benchmark_3way/
    ├── audio/
    ├── results.json
    └── summary.csv
```

These outputs are local and Git-ignored.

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

Never commit `.env` files or expose credentials and private model identifiers in source code, logs, or public documentation.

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

**210 offline tests passing**, covering:

- Deterministic evaluation metrics.
- API validation and responses.
- Mocked Sarvam adapter behavior.
- Isolated latest-TTS adapter behavior.
- Three-way benchmark runner functionality.
- JSONL dataset structure.

The offline tests do not make network calls or consume model credits.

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
- Dry-run benchmark validation.
- FastAPI health and evaluation endpoints.
- 210 passing offline tests.

### Next Steps

- Repeated multi-run benchmarking with at least five runs per prompt and model.
- Median, mean, p95, and latency-variance analysis.
- Inspection of exact `mix_numbers` references and STT transcripts.
- Expanded long-form Hindi and code-mixed conversational prompts.
- Duration-aware speech evaluation.
- Audio quality assessment beyond automated round-trip metrics.
- Persistent result storage.
- Frontend evaluation interface and experiment dashboards.

---

**BhashaBench is being built around one principle: multilingual AI should be evaluated across the details that matter, not hidden behind a single score.**

Built for the **Sarvam Year-End Hackathon 2026**.

`@SarvamAI` `@SarvamForDevs` `#SarvamYearEndHackathon`
