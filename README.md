# BhashaBench

BhashaBench is a reproducible multilingual AI evaluation foundation focused on Indian-language applications. Its first milestone establishes an offline, deterministic scoring engine, reference examples for Hindi-English and Devanagari text, an isolated Sarvam chat adapter, and a small HTTP API for evaluating text pairs.

## Problem statement

Transcription quality is not captured by a single broad score. A system can produce a plausible sentence while dropping a number, changing an entity, or mishandling a Hindi-English language switch. BhashaBench reports those dimensions independently so benchmark users can inspect where outputs differ.

## Core features

- Pure Python word and character error rates with Unicode-aware normalization.
- Numeric and entity multiset F1 scores that penalize both missing and extra occurrences.
- A Latin/Devanagari token-distribution similarity metric.
- A reference-only JSONL sample set covering code-switching, names, organizations, dates, currency, decimals, and number sequences.
- An optional Sarvam model adapter kept separate from evaluation logic.
- FastAPI health and evaluation endpoints that require no model credentials.

## Architecture

The system keeps three concerns independent:

1. **Deterministic Evaluation Engine** — `backend/app/metrics/evaluator.py` contains pure functions. Scores are reproducible and need no internet, database, or model access.
2. **Model Adapter Layer** — `backend/app/adapters/sarvam_llm.py` provides an optional Sarvam chat-completions integration. It is not imported by the evaluation endpoint and cannot change how metrics are calculated.
3. **Benchmark Runner / API Layer** — the current `backend/app/main.py` exposes health and pair-evaluation routes. Dataset orchestration, experiment tracking, and a full benchmark runner are not implemented in this milestone.

## Evaluation metrics

| Metric | Method | Direction | Range |
| --- | --- | --- | --- |
| `wer` | Word error rate | Lower is better | `>= 0.0`, can exceed `1.0` |
| `cer` | Character error rate | Lower is better | `>= 0.0`, can exceed `1.0` |
| `numeric_accuracy` | Multiset F1 | Higher is better | `[0.0, 1.0]` |
| `entity_accuracy` | Multiset F1 | Higher is better | `[0.0, 1.0]` or `null` |
| `code_switch_accuracy` | Script-distribution similarity | Higher is better | `[0.0, 1.0]` |

Despite their names, `numeric_accuracy` and `entity_accuracy` are not simple accuracy (correct / total). They are multiset F1 scores: the harmonic mean of precision and recall over occurrences.

- **WER** — Levenshtein word edit distance divided by the normalized reference word count. Insertions can result in values above 1. An empty reference scores 0 for an empty hypothesis and 1 otherwise.
- **CER** — Levenshtein character edit distance divided by normalized reference characters after spaces are removed. Empty-reference behavior follows the same safe convention as WER.
- **Numeric accuracy** — multiset F1 over integer and decimal occurrences, compared exactly without rounding. Repeated values remain repeated; both omissions and additions reduce the score. Leading and trailing zeroes are canonicalized (`3.50` equals `3.5`). Valid Western or Indian comma grouping is a thousands separator (`1,000` is 1000; `₹1,50,000` is 150000). Otherwise a single comma is a decimal comma (`1,5` is 1.5), and other comma-joined digits are separate numbers. Hyphenated phone numbers are read as separate numbers. Spelled-out numbers and digits followed directly by letters are not extracted. Two texts with no numbers score 1.
- **Entity accuracy** — multiset F1 over normalized full entity phrases. A phrase matches only as a whole, and repeated occurrences remain significant. The score is `null` if either entity list is omitted, and 1 if both are explicitly empty.
- **Code-switch accuracy** — Latin vs. Devanagari script-distribution similarity, calculated as one minus the total-variation distance between token proportions. This is **not semantic preservation**; two texts with the same script mix can score highly despite different meanings. Romanized Hindi counts as Latin script and is not distinguished from English. Unsupported-script-only inputs have no recognized distribution and match one another, but score zero against supported-script text.

`evaluate_pair()` returns all five metrics independently. It intentionally does not create an opaque composite reliability score.

## Dataset

`datasets/hindi_english_switch.jsonl` contains 24 reference benchmark samples. Each line is a separate JSON record with an ID, input text, reference text, expected entities, and category. They are illustrative references, not model outputs or reported evaluation results.

## Technology stack

- Python 3.12
- FastAPI and Uvicorn
- Pydantic request validation
- Sarvam's `sarvamai` SDK (optional adapter use)
- Pytest and HTTPX for offline tests

## Local installation (Windows PowerShell)

Python 3.12 is required. From the repository root, create `.venv` only if it does not already exist, then install the dependencies:

```powershell
if (-not (Test-Path .venv)) { python -m venv .venv }
.\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
```

The evaluation API and test suite do not need `SARVAM_API_KEY`. To use the optional model adapter, copy `backend\.env.example` to `backend\.env` and replace the placeholder locally, or set `SARVAM_API_KEY` and optionally `SARVAM_CHAT_MODEL` in the process environment. Never commit `.env` or paste a key into source code.

Run the API from the repository root:

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --reload
```

## API examples

Health check:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
```

Evaluate a pair:

```powershell
$body = @{
    reference = "Kal meeting hai tomorrow"
    hypothesis = "Kal meeting hai tomorrow"
    expected_entities = @()
    predicted_entities = @()
} | ConvertTo-Json
Invoke-RestMethod -Uri http://127.0.0.1:8000/api/evaluate -Method Post -ContentType "application/json" -Body $body
```

Invalid request shapes, unknown fields, and `reference` or `hypothesis` values longer than 10,000 characters receive FastAPI/Pydantic HTTP 422 validation responses. The evaluation route does not initialize the adapter or require credentials.

## Testing

From the backend directory in PowerShell:

```powershell
$env:PYTHONPATH = "."
..\.venv\Scripts\python.exe -m pytest -v
```

The tests cover all deterministic metrics, API validation and responses, mocked adapter behavior, and JSONL structure. They do not make network calls or consume model credits.

## Security notes

- Source files are intended to contain no API credentials. `.env` and `.env.*` files are ignored, and only an example template is provided. Ignore rules do not cover already tracked or force-added files, so review staged changes before committing.
- The Sarvam adapter does not print or log keys and replaces SDK failures with a sanitized error message.
- The metrics and evaluation endpoint operate entirely offline.

## Current implementation status

Implemented: deterministic text-pair metrics, the 24-record reference dataset, the optional Sarvam chat adapter, and health/evaluation API endpoints with tests. Not implemented: audio ingestion or transcription, Saaras or Bulbul integrations, benchmark orchestration, persistent result storage, frontend behavior, and experiment dashboards. No model evaluation results are claimed.