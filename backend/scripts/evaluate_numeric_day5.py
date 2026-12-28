"""Score numeric preservation on the saved nine-language pilot. Offline: no API calls, no .env.

    python backend/scripts/evaluate_numeric_day5.py

Reads the pilot ``results.json`` and writes only to ``outputs/numeric_preservation_day5/``.
"""

import csv
import hashlib
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.metrics.evaluator import calculate_cer, calculate_wer
from app.metrics.numeric import evaluate_numeric_preservation, extract_numeric_entities, normalize_digits

SOURCE = ROOT / "outputs" / "multilingual_9lang_v3_v4_pilot" / "results.json"
OUTPUT_DIR = ROOT / "outputs" / "numeric_preservation_day5"
MODELS = ("bulbul:v3", "bulbul:v4-flash")
LANGUAGES = ("bn-IN", "ta-IN", "te-IN", "mr-IN", "gu-IN", "kn-IN", "ml-IN", "pa-IN", "od-IN")
SCORES = ("precision", "recall", "f1")


def surface_differences(reference: str, hypothesis: str) -> list[str]:
    """Describe how this pilot's transcripts write "28 December" and "1499" differently."""
    reference, hypothesis = normalize_digits(reference), normalize_digits(hypothesis)
    differences = []
    if "December" in reference and "December" not in hypothesis:
        differences.append("month written in native script")
    words = hypothesis.split()
    for previous, word in zip(words, words[1:]):
        is_month = any(key.startswith("DATE:") for key in extract_numeric_entities(f"{previous} 1"))
        if word.startswith("28") and is_month:
            differences.append("month before day")
    if "₹" in hypothesis and "₹" not in reference:
        differences.append("currency word written as ₹")
    if "1,499" in hypothesis:
        differences.append("thousands separator added")
    if "1499" in reference and "1499" not in hypothesis.replace(",", ""):
        differences.append("amount written in words")
    if "ఒక 1,499" in hypothesis:
        differences.append("extra word 'ఒక' before the digits (ignored by the metric)")
    return differences


def evaluate_record(record: dict) -> dict:
    reference, hypothesis = record["prompt"], record["transcript"]
    result = evaluate_numeric_preservation(reference, hypothesis, record["language"])
    return {
        "id": record["id"],
        "model": record["model"],
        "language": record["language"],
        "reference_text": reference,
        "hypothesis_text": hypothesis,
        "cer": record["cer"],
        "wer": record["wer"],
        "precision": result.precision,
        "recall": result.recall,
        "f1": result.f1,
        "exact_match": result.exact_match,
        "reference_entities": dict(result.reference_entities),
        "hypothesis_entities": dict(result.hypothesis_entities),
        "missing_entities": dict(result.reference_entities - result.hypothesis_entities),
        "additional_entities": dict(result.hypothesis_entities - result.reference_entities),
        "surface_differences": surface_differences(reference, hypothesis),
    }


def summarize_models(rows: list[dict]) -> list[dict]:
    summaries = []
    for model in MODELS:
        group = [row for row in rows if row["model"] == model]
        exact = sum(row["exact_match"] for row in group)
        summaries.append({
            "model": model,
            "records": len(group),
            **{f"mean_{name}": round(statistics.mean(row[name] for row in group), 4) for name in SCORES},
            "exact_matches": exact,
            "exact_match_percentage": round(100 * exact / len(group), 2),
        })
    return summaries


def summarize_languages(rows: list[dict]) -> list[dict]:
    by_key = {(row["language"], row["model"]): row for row in rows}
    return [
        {
            "language": language,
            "f1_bulbul_v3": by_key[language, MODELS[0]]["f1"],
            "f1_bulbul_v4_flash": by_key[language, MODELS[1]]["f1"],
            "identical_extracted_entities": (
                by_key[language, MODELS[0]]["hypothesis_entities"]
                == by_key[language, MODELS[1]]["hypothesis_entities"]
            ),
        }
        for language in LANGUAGES
    ]


def format_entities(entities: dict) -> str:
    return ", ".join(f"{key}" + (f" x{count}" if count > 1 else "") for key, count in sorted(entities.items())) or "-"


def markdown_table(headers: list[str], rows: list[list]) -> str:
    lines = [headers, ["---"] * len(headers), *rows]
    return "\n".join("| " + " | ".join(str(cell) for cell in line) + " |" for line in lines)


def records_labelled(rows: list[dict], predicate) -> str:
    return ", ".join(f"{row['language']} ({row['model']})" for row in rows if predicate(row)) or "None"


def mismatched(row: dict, category: str) -> bool:
    return all(
        any(key.startswith(category) for key in row[side]) for side in ("missing_entities", "additional_entities")
    )


def build_report(rows: list[dict], models: list[dict], languages: list[dict]) -> str:
    differences = Counter(difference for row in rows for difference in row["surface_differences"])
    normalized = [
        [difference, count, sum(row["exact_match"] for row in rows if difference in row["surface_differences"])]
        for difference, count in differences.most_common()
    ]
    reference_sets = {format_entities(row["reference_entities"]) for row in rows}
    sections = [
        "### Numeric preservation: nine-language pilot (offline re-evaluation)",
        "Derived from saved transcripts. No model was run, so these are not new benchmark results.",
        "### Methodology",
        "\n".join((
            f"- Input: `{SOURCE.relative_to(ROOT).as_posix()}`; reference `prompt`, hypothesis `transcript`.",
            "- Entities: `DATE:MM-DD`, `INR:amount`, `PCT:value`, `NUM:value`, compared as multisets.",
            "- Indic digits, valid Western or Indian comma grouping, decimal commas and scale words after digits "
            "(such as lakh and crore) are normalized; values are exact.",
            "- DD/MM and DD-MM are dates only when the day is 13 or more and the month has two digits.",
            "- Precision, recall and F1 are rounded to four decimals. Exact match means identical multisets.",
            "- CER and WER are the values saved by the pilot (lower is better, can exceed 1).",
        )),
        "### Supported languages and limitations",
        "\n".join((
            f"- Languages evaluated: {', '.join(LANGUAGES)}.",
            "- Month names: English and the language of each record; no native abbreviations.",
            "- Spoken numbers: Telugu only, up to 99,999. Other languages need digits.",
            "- A Telugu number word in an unlisted spelling can leave a partial value.",
            "- Ambiguous numeric dates (03/04) and dates with a year (28/12/2026) stay plain numbers, not dates.",
            "- Native hundreds and thousands after digits (5 వేల), unlisted inflections and abbreviations (5 cr) are "
            "not scaled, so a wrong scale can still go unnoticed there.",
            "- Scaled parts are not added up: 5 lakh 50 thousand is two values.",
            "- A spoken \"minus\" is not read in languages other than Telugu (Telugu sequences with it are dropped).",
        )),
        "### Model-level results",
        markdown_table(
            ["Model", "Records", "Mean precision", "Mean recall", "Mean F1", "Exact matches", "Exact %"],
            [list(summary.values()) for summary in models],
        ),
        "### Language-level results",
        markdown_table(
            ["Language", "F1 bulbul:v3", "F1 bulbul:v4-flash", "Identical extracted entities"],
            [list(summary.values()) for summary in languages],
        ),
        "### All records",
        markdown_table(
            ["Model", "Language", "CER", "WER", "P", "R", "F1", "Exact", "Reference", "Hypothesis"],
            [
                [
                    row["model"], row["language"], f"{row['cer']:.4f}", f"{row['wer']:.4f}", row["precision"],
                    row["recall"], row["f1"], row["exact_match"], format_entities(row["reference_entities"]),
                    format_entities(row["hypothesis_entities"]),
                ]
                for row in rows
            ],
        ),
        "### Numeric mismatches",
        "\n".join((
            f"- Incorrect dates: {records_labelled(rows, lambda row: mismatched(row, 'DATE:'))}",
            f"- Incorrect monetary amounts: {records_labelled(rows, lambda row: mismatched(row, 'INR:'))}",
            f"- Missing entities: {records_labelled(rows, lambda row: row['missing_entities'])}",
            f"- Additional entities: {records_labelled(rows, lambda row: row['additional_entities'])}",
        )),
        "### Formatting differences",
        "A difference counts as normalized only where the extracted entities are identical.",
        markdown_table(["Difference", "Records", "Of which exact entity match"], normalized),
        "### Records needing caution",
        "\n".join((
            "- Amount read by the Telugu spoken-number grammar: "
            f"{records_labelled(rows, lambda row: 'amount written in words' in row['surface_differences'])}.",
            "- Unexplained `ఒక` before the digits: "
            f"{records_labelled(rows, lambda row: any('ఒక' in d for d in row['surface_differences']))}. "
            "The text alone cannot show whether this is an STT artifact or something audible in the clip.",
        )),
        "### Important caveats",
        "\n".join((
            f"- Distinct reference entity sets across all records: {'; '.join(sorted(reference_sets))}. "
            "This tests one date and one amount, not numeric handling in general.",
            "- There is one sample per language and model, so the models cannot be ranked from this.",
            "- Each score covers TTS followed by STT. STT number formatting or errors cannot be separated from TTS.",
            "- Matching entities do not show that the sentence is correct; they ignore all other words.",
            "- No percentage, decimal, negative, scaled or repeated value and no numeric date occurs in this data; "
            "only unit tests cover those.",
            "- No audio was listened to, and the extraction rules have not had a native-speaker review.",
        )),
    ]
    return "\n\n".join(sections) + "\n"


def main() -> None:
    source_bytes = SOURCE.read_bytes()
    records = json.loads(source_bytes.decode("utf-8"))
    pairs = {(record["language"], record["model"]) for record in records}
    if len(records) != 18 or pairs != {(language, model) for language in LANGUAGES for model in MODELS}:
        raise SystemExit(f"Expected one record per language and model (18), got {len(records)}")
    if any(not isinstance(record.get(key), str) for record in records for key in ("prompt", "transcript")):
        raise SystemExit("Every record needs a text prompt and transcript")
    print(f"Record keys: {', '.join(records[0])}")

    rows = [evaluate_record(record) for record in records]
    models, languages = summarize_models(rows), summarize_languages(rows)
    stale = [
        row["id"] for row in rows
        if (row["cer"], row["wer"]) != (
            calculate_cer(row["reference_text"], row["hypothesis_text"]),
            calculate_wer(row["reference_text"], row["hypothesis_text"]),
        )
    ]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    evaluation = {
        "source": SOURCE.relative_to(ROOT).as_posix(),
        "source_sha256": hashlib.sha256(source_bytes).hexdigest(),
        "records": rows,
        "by_model": models,
        "by_language": languages,
    }
    (OUTPUT_DIR / "evaluation.json").write_text(
        json.dumps(evaluation, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    fields = [key for key in rows[0] if key not in ("missing_entities", "additional_entities")]
    # The BOM lets Excel display Indic text correctly.
    with (OUTPUT_DIR / "summary.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(
            row | {
                "reference_entities": format_entities(row["reference_entities"]),
                "hypothesis_entities": format_entities(row["hypothesis_entities"]),
                "surface_differences": "; ".join(row["surface_differences"]),
            }
            for row in rows
        )
    (OUTPUT_DIR / "report.md").write_text(build_report(rows, models, languages), encoding="utf-8")

    # Only ASCII is printed, so any console code page works.
    line = "{:<16}{:<7}{:>7}{:>8}{:>6}{:>6}{:>6} {:<6} {:<24} {}"
    print(line.format("model", "lang", "CER", "WER", "P", "R", "F1", "exact", "reference", "hypothesis"))
    for row in rows:
        print(line.format(
            row["model"], row["language"], f"{row['cer']:.4f}", f"{row['wer']:.4f}", row["precision"],
            row["recall"], row["f1"], str(row["exact_match"]), format_entities(row["reference_entities"]),
            format_entities(row["hypothesis_entities"]),
        ))
    for summary in (*models, *languages):
        print(summary)
    print(f"Saved CER/WER differing from a recomputation: {stale or 'none'}")
    print(f"Written to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
