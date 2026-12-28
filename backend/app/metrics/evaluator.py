"""Pure, deterministic metrics for comparing reference and predicted text."""

from collections import Counter
import re
from typing import Any
import unicodedata

from .numeric import evaluate_numeric_preservation


_CURRENCY_PREFIX_PATTERN = re.compile(r"(?<![^\W\d_])(?:rs\.?|inr)(?=[-+]?\d)", re.IGNORECASE)
_NUMBER_PATTERN = re.compile(r"(?<!\w)[-+]?\d+(?:,\d+)*(?:\.\d+)?(?!\w|,\d)")
_GROUPED_INTEGER_PATTERN = re.compile(r"\d{1,3}(?:,\d{3})+|\d{1,2}(?:,\d{2})*,\d{3}")


def normalize_text(text: str) -> str:
    """Normalize whitespace, punctuation, and Latin casing without losing Devanagari."""
    text = unicodedata.normalize("NFC", text)
    normalized_characters: list[str] = []

    for index, character in enumerate(text):
        category = unicodedata.category(character)
        if category.startswith("P"):
            is_decimal_point = (
                character == "."
                and index > 0
                and index + 1 < len(text)
                and text[index - 1].isdecimal()
                and text[index + 1].isdecimal()
            )
            normalized_characters.append(character if is_decimal_point else " ")
        elif character.isspace() or category.startswith("Z"):
            normalized_characters.append(" ")
        else:
            name = unicodedata.name(character, "")
            normalized_characters.append(character.lower() if "LATIN" in name else character)

    return " ".join("".join(normalized_characters).split())


def _levenshtein_distance(reference: list[str], hypothesis: list[str]) -> int:
    """Return edit distance using O(min(n, m)) memory."""
    if len(reference) < len(hypothesis):
        reference, hypothesis = hypothesis, reference

    previous_row = list(range(len(hypothesis) + 1))
    for reference_index, reference_item in enumerate(reference, start=1):
        current_row = [reference_index]
        for hypothesis_index, hypothesis_item in enumerate(hypothesis, start=1):
            insertion = current_row[hypothesis_index - 1] + 1
            deletion = previous_row[hypothesis_index] + 1
            substitution = previous_row[hypothesis_index - 1] + (reference_item != hypothesis_item)
            current_row.append(min(insertion, deletion, substitution))
        previous_row = current_row
    return previous_row[-1]


def calculate_wer(reference: str, hypothesis: str) -> float:
    """Calculate word error rate.

    Lower is better. The range is >= 0.0; insertions can make the score exceed 1.0.
    """
    reference_words = normalize_text(reference).split()
    hypothesis_words = normalize_text(hypothesis).split()
    if not reference_words:
        return 0.0 if not hypothesis_words else 1.0
    return _levenshtein_distance(reference_words, hypothesis_words) / len(reference_words)


def calculate_cer(reference: str, hypothesis: str) -> float:
    """Calculate character error rate after normalization and removal of spaces.

    Lower is better. The range is >= 0.0; insertions can make the score exceed 1.0.
    """
    reference_characters = list(normalize_text(reference).replace(" ", ""))
    hypothesis_characters = list(normalize_text(hypothesis).replace(" ", ""))
    if not reference_characters:
        return 0.0 if not hypothesis_characters else 1.0
    return _levenshtein_distance(reference_characters, hypothesis_characters) / len(reference_characters)


def _canonical_number(number: str) -> str:
    """Return an exact ASCII form of an unseparated number, without any rounding."""
    ascii_number = "".join(
        str(unicodedata.decimal(character)) if character.isdecimal() else character for character in number
    )
    integer, _, fraction = ascii_number.lstrip("+-").partition(".")
    integer = integer.lstrip("0") or "0"
    fraction = fraction.rstrip("0")
    value = f"{integer}.{fraction}" if fraction else integer
    return f"-{value}" if ascii_number.startswith("-") and value != "0" else value


def extract_numbers(text: str) -> Counter[str]:
    """Count the numbers in text as exact canonical strings.

    Commas are interpreted as follows:

    - Valid Western (``1,234,567``) or Indian (``1,23,456``) grouping is a
      thousands separator, optionally followed by a dot decimal. This takes
      precedence, so ``1,000`` is one thousand.
    - Otherwise, a single comma with no dot is a decimal comma (``1,5`` is 1.5).
    - Any other comma-joined digits are separate numbers (``1,2,3`` is 1, 2, 3).

    Hyphens do not join digits: the phone number ``98765-43210`` is the two
    numbers 98765 and 43210. ``Rs``, ``Rs.`` and ``INR`` prefixes and currency
    symbols are ignored. Digits followed directly by letters are not extracted.
    """
    text = _CURRENCY_PREFIX_PATTERN.sub(" ", unicodedata.normalize("NFC", text))
    numbers: Counter[str] = Counter()
    for match in _NUMBER_PATTERN.finditer(text):
        token = match.group()
        integer, dot, fraction = token.lstrip("+-").partition(".")
        sign = "-" if token.startswith("-") else ""
        if "," not in integer:
            values = [token]
        elif _GROUPED_INTEGER_PATTERN.fullmatch(integer):
            values = [sign + integer.replace(",", "") + dot + fraction]
        elif not dot and integer.count(",") == 1:
            values = [sign + integer.replace(",", ".")]
        else:
            values = (sign + integer + dot + fraction).split(",")
        numbers.update(_canonical_number(value) for value in values)
    return numbers


def _multiset_f1(reference: Counter[str], hypothesis: Counter[str]) -> float:
    if not reference and not hypothesis:
        return 1.0
    if not reference or not hypothesis:
        return 0.0

    matches = sum((reference & hypothesis).values())
    precision = matches / sum(hypothesis.values())
    recall = matches / sum(reference.values())
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def numeric_accuracy(reference: str, hypothesis: str) -> float:
    """Return multiset F1 for extracted numbers, preserving duplicate occurrences.

    Higher is better, in [0.0, 1.0]. See ``extract_numbers`` for how numbers are read.
    """
    return _multiset_f1(extract_numbers(reference), extract_numbers(hypothesis))


def _entity_phrases(entities: list[str]) -> Counter[str]:
    """Count normalized full entity phrases, ignoring those that normalize to nothing."""
    return Counter(phrase for entity in entities if (phrase := normalize_text(entity)))


def entity_accuracy(expected_entities: list[str], predicted_entities: list[str]) -> float:
    """Return multiset F1 over normalized full entity phrases.

    Higher is better, in [0.0, 1.0]. A phrase matches only as a whole.
    """
    return _multiset_f1(_entity_phrases(expected_entities), _entity_phrases(predicted_entities))


def _script_token_counts(text: str) -> Counter[str]:
    counts: Counter[str] = Counter()
    for token in normalize_text(text).split():
        scripts: set[str] = set()
        for character in token:
            name = unicodedata.name(character, "")
            if "LATIN" in name:
                scripts.add("latin")
            elif "DEVANAGARI" in name:
                scripts.add("devanagari")
        for script in scripts:
            counts[script] += 1
    return counts


def code_switch_accuracy(reference: str, hypothesis: str) -> float:
    """Measure Latin vs. Devanagari script-distribution similarity.

    Higher is better, in [0.0, 1.0]. This does not measure semantic preservation
    and does not detect romanized Hindi, which counts as Latin script.
    """
    reference_counts = _script_token_counts(reference)
    hypothesis_counts = _script_token_counts(hypothesis)
    if not reference_counts and not hypothesis_counts:
        return 1.0
    if not reference_counts or not hypothesis_counts:
        return 0.0

    reference_total = sum(reference_counts.values())
    hypothesis_total = sum(hypothesis_counts.values())
    distance = sum(
        abs(reference_counts[script] / reference_total - hypothesis_counts[script] / hypothesis_total)
        for script in ("latin", "devanagari")
    )
    return max(0.0, min(1.0, 1.0 - distance / 2))


def evaluate_pair(
    reference: str,
    hypothesis: str,
    expected_entities: list[str] | None = None,
    predicted_entities: list[str] | None = None,
    language: str | None = None,
) -> dict[str, Any]:
    """Return each benchmark metric independently, without a composite score.

    ``wer`` and ``cer`` are lower-is-better (>= 0.0, can exceed 1.0). The other
    three are higher-is-better, in [0.0, 1.0]. ``entity_accuracy`` is None when
    either entity list is None, because the evaluation is incomplete.

    Giving a ``language`` (such as ``te-IN``) adds the six ``numeric_*`` fields of
    ``evaluate_numeric_preservation``: precision, recall and F1 in [0.0, 1.0],
    whether the entities match exactly, and the entity counts of each text. Without
    it, the result keeps only the five fields above. ``numeric_accuracy`` compares
    bare numbers and is not affected by ``language``.
    """
    scores: dict[str, Any] = {
        "wer": calculate_wer(reference, hypothesis),
        "cer": calculate_cer(reference, hypothesis),
        "numeric_accuracy": numeric_accuracy(reference, hypothesis),
        "entity_accuracy": (
            None
            if expected_entities is None or predicted_entities is None
            else entity_accuracy(expected_entities, predicted_entities)
        ),
        "code_switch_accuracy": code_switch_accuracy(reference, hypothesis),
    }
    if language is not None:
        numeric = evaluate_numeric_preservation(reference, hypothesis, language)
        scores |= {
            "numeric_precision": numeric.precision,
            "numeric_recall": numeric.recall,
            "numeric_f1": numeric.f1,
            "numeric_exact_match": numeric.exact_match,
            "numeric_reference_entities": dict(numeric.reference_entities),
            "numeric_hypothesis_entities": dict(numeric.hypothesis_entities),
        }
    return scores