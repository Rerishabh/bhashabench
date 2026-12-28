"""Language-aware numeric preservation metric.

It does not depend on ``evaluator``; ``evaluate_pair`` calls it when given a language.

Entities are ``DATE:MM-DD``, ``INR:amount``, ``PCT:value`` and ``NUM:value``.

Commas:

- Valid Western (``1,234,567``) or Indian (``1,25,000``) grouping is removed, so ``1,499`` is 1499.
- Otherwise one comma before one or two digits, or after a lone zero, is a decimal comma
  (``1,5`` is 1.5, ``0,125`` is 0.125). An unspaced list such as ``5,10`` is therefore read as 5.1.
- Any other comma separates numbers (``1,2,3``; ``1234,567``). ``evaluator.extract_numbers`` has its own rules.
- Dots are never grouping, so ``1.499,50`` is not read as 1499.5.

Scale words directly after digits:

- English hundred, thousand, lakh/lac, million, crore and billion; native lakh and crore words of the
  pilot languages and Hindi. ``₹5 lakh``, ``₹5lakh`` and ``₹5-lakh`` are all ``INR:500000``.
- Increasing scales multiply (``5 lakh crore``). Any other chain (``5 lakh lakh``) is rejected with its number.
- Not applied, leaving the bare number: abbreviations (``5 cr``, ``5k``), native hundreds and thousands
  (``5 వేల``) and unlisted inflections (``5 लाखांचे``).
- Parts are not added up (``5 lakh 50 thousand`` is two entities), and in ``5-10 lakh`` only 10 is scaled.

Numeric dates:

- ``DD/MM`` and ``DD-MM`` are dates only if the day is 13 or more, the month has two digits and that day
  exists. A range, score or ratio of the same shape (``20-10``) is also read as a date.
- If both parts are 12 or less (``03/04``) the order is not guessed. These, impossible dates (``32/12``),
  month-first dates (``12/28``) and dates with a year (``28/12/2026``) stay plain numbers. Plain numbers
  have no order, so ``03/04`` matches ``04/03`` and does not match ``3 April``.

Telugu spoken numbers:

- Units, 10-19, tens, hundreds and thousands, up to 99,999, following one fixed grammar.
- This is not general Telugu number understanding. Lakh, crore, fractions, "minus" and malformed
  sequences are rejected whole, but a number word in an unlisted spelling ends the sequence, so a
  partial value can sometimes be read.
- Spoken numbers in every other language, English included, are ignored.

Other limitations:

- Month names: English, plus December in the nine pilot languages only. Years are plain numbers.
- Only ``-``, ``−`` and ``+`` attached to a number or currency marker are signs.
- Percentages need ``%``, "percent" or "per cent".
"""

from collections import Counter
from dataclasses import dataclass
from decimal import Decimal
import re
import unicodedata


# Code points of digit zero: Devanagari, Bengali, Gurmukhi, Gujarati, Odia, Tamil, Telugu, Kannada, Malayalam.
_INDIC_ZEROS = (0x0966, 0x09E6, 0x0A66, 0x0AE6, 0x0B66, 0x0BE6, 0x0C66, 0x0CE6, 0x0D66)
_DIGIT_TABLE = {zero + value: str(value) for zero in _INDIC_ZEROS for value in range(10)}

# Letters and signs of the Indic blocks, without the danda (U+0964, U+0965), which is punctuation.
_INDIC = r"\u0900-\u0963\u0966-\u0D7F\u200D"

_ENGLISH_MONTHS = (
    r"january|jan", r"february|feb", r"march|mar", r"april|apr", r"(?-i:May|MAY)", r"june|jun",
    r"july|jul", r"august|aug", r"september|sept|sep", r"october|oct", r"november|nov", r"december|dec",
)
# Bengali, Tamil, Telugu, Marathi, Gujarati, Kannada, Malayalam (and its older chillu spelling), Punjabi, Odia.
_NATIVE_DECEMBER = unicodedata.normalize(
    "NFC",
    "ডিসেম্বর|டிசம்பர்|డిసెంబర్|डिसेंबर|ડિસેમ્બર|ಡಿಸೆಂಬರ್|ഡിസംബർ|ഡിസംബര്\u200d|ਦਸੰਬਰ|ଡିସେମ୍ବର",
)
_ENGLISH_MONTH = rf"(?<![A-Za-z])(?:{'|'.join(_ENGLISH_MONTHS)})(?![A-Za-z])"
_NATIVE_MONTH = rf"(?<![{_INDIC}])(?:{_NATIVE_DECEMBER})"
_DAY = r"(?:3[01]|[12][0-9]|0?[1-9])"
_ORDINAL = r"(?:st|nd|rd|th)?"
# A native month may carry a suffix after the day ("28 ડિસેમ્બરના"), but not before it.
_DATE_PATTERN = re.compile(
    rf"(?<![0-9.,])(?P<day_first>{_DAY}){_ORDINAL}(?![0-9])\s*(?:-\s*|of\s+)?"
    rf"(?P<month_second>{_ENGLISH_MONTH}|{_NATIVE_MONTH})"
    rf"|(?P<month_first>{_ENGLISH_MONTH}|{_NATIVE_MONTH}(?![{_INDIC}]))\.?\s*(?:-\s*)?"
    rf"(?P<day_second>{_DAY}){_ORDINAL}(?![0-9A-Za-z]|[.,][0-9])",
    re.IGNORECASE,
)

# Pilot-language currency stems (Bengali, Tamil, Telugu, Marathi, Gujarati, Kannada, Malayalam,
# Punjabi, Odia). The Malayalam lookahead excludes words such as രൂപം ("shape").
_NATIVE_CURRENCY = unicodedata.normalize(
    "NFC",
    "টাকা|ரூபாய|రూపాయ|रुपय|રૂપિય|ರೂಪಾಯ|രൂപ(?!ം|ങ|ത്ത)|ਰੁਪਏ|ਰੁਪਇਆ|ਰੁਪਿਆ|ଟଙ୍କା",
)
_CURRENCY_PREFIX = r"(?:₹|(?<![A-Za-z])(?:Rs\.?|INR))"
_CURRENCY_SUFFIX = (
    r"(?:rupees?(?![A-Za-z])"
    r"|(?:₹|(?:INR|Rs\.?)(?![A-Za-z]))(?!\s*[-+−]?[0-9])"
    rf"|{_NATIVE_CURRENCY})"
)
_PERCENT = r"(?:%|％|(?:percent|per cent)(?![A-Za-z]))"

# Scale words by power of ten. Native words: Hindi/Marathi, Bengali, Gujarati, Kannada, Malayalam, Tamil,
# Telugu, Punjabi, Odia.
_SCALE_POWERS = {
    unicodedata.normalize("NFC", word): power
    for power, words in {
        2: "hundred hundreds",
        3: "thousand thousands",
        5: "lakh lakhs lac lacs लाख লাখ লক্ষ લાખ ಲಕ್ಷ ലക്ഷം லட்சம் இலட்சம் లక్ష లక్షల లక్షలు ਲੱਖ ଲକ୍ଷ",
        6: "million millions",
        7: "crore crores करोड़ करोड कोटी कोटि কোটি કરોડ ಕೋಟಿ കോടി கோடி కోటి కోట్ల కోట్లు ਕਰੋੜ କୋଟି",
        9: "billion billions",
    }.items()
    for word in words.split()
}
_SCALE = (
    rf"(?:(?:{'|'.join(word for word in _SCALE_POWERS if word.isascii())})(?![A-Za-z])"
    rf"|(?:{'|'.join(word for word in _SCALE_POWERS if not word.isascii())})(?![{_INDIC}]))"
)
_SCALE_PATTERN = re.compile(_SCALE, re.IGNORECASE)

_DAYS_IN_MONTH = (31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)
# The surrounding checks exclude amounts, percentages, time ranges, longer sequences and codes.
_NUMERIC_DATE_PATTERN = re.compile(
    rf"(?P<currency>{_CURRENCY_PREFIX}\s*)?"
    r"(?<![0-9A-Za-z/+\-−])(?<![0-9][.,:])"
    r"(?P<day>1[3-9]|2[0-9]|3[01])[/-](?P<month>0[1-9]|1[0-2])"
    rf"(?![0-9A-Za-z/]|[-−.,:][0-9]|\s*(?:{_PERCENT}|{_CURRENCY_SUFFIX}|{_SCALE}))",
    re.IGNORECASE,
)

_SIGN = rf"(?<![0-9A-Za-z{_INDIC}])[-+−]"
_AMOUNT_PATTERN = re.compile(
    rf"(?P<outer_sign>{_SIGN})?"
    rf"(?:(?P<prefix>{_CURRENCY_PREFIX})\s*)?"
    rf"(?P<sign>{_SIGN})?"
    r"(?P<number>[0-9]+(?:,[0-9]+)*(?:\.[0-9]+)?|(?<![^\s₹+\-−(])\.[0-9]+)"
    rf"(?P<scales>(?:(?:\s*|-){_SCALE})+)?"
    rf"(?:(?P<percent>\s*{_PERCENT})|(?P<suffix>\s*{_CURRENCY_SUFFIX}))?",
    re.IGNORECASE,
)
_GROUPED_INTEGER_PATTERN = re.compile(r"[1-9][0-9]{0,2}(?:,[0-9]{3})+|[1-9][0-9]?(?:,[0-9]{2})*,[0-9]{3}")
_DECIMAL_COMMA_PATTERN = re.compile(r"[0-9]+,[0-9]{1,2}|0,[0-9]+")

_TELUGU_ONE = frozenset({"ఒక", "ఒక్క"})
_TELUGU_UNITS = {
    "ఒకటి": 1, "రెండు": 2, "మూడు": 3, "నాలుగు": 4, "ఐదు": 5, "అయిదు": 5, "ఆరు": 6, "ఏడు": 7,
    "ఎనిమిది": 8, "తొమ్మిది": 9,
}
_TELUGU_TEENS = {
    "పది": 10, "పదకొండు": 11, "పన్నెండు": 12, "పదమూడు": 13, "పద్నాలుగు": 14, "పధ్నాలుగు": 14,
    "పదిహేను": 15, "పదహారు": 16, "పదిహేడు": 17, "పద్దెనిమిది": 18, "పంతొమ్మిది": 19,
}
_TELUGU_TENS = {
    "ఇరవై": 20, "ముప్పై": 30, "ముప్ఫై": 30, "నలభై": 40, "నలబై": 40, "యాభై": 50, "యాబై": 50,
    "అరవై": 60, "డెబ్బై": 70, "ఎనభై": 80, "ఎనబై": 80, "తొంభై": 90, "తొంబై": 90,
}
# "One thousand / hundred" forms, then plural forms that need a multiplier.
_TELUGU_THOUSAND = frozenset({"వెయ్యి", "వేయి"})
_TELUGU_THOUSANDS = frozenset({"వేల", "వేలు"})
_TELUGU_HUNDRED = frozenset({"వంద", "నూరు", "నూట"})
_TELUGU_HUNDREDS = frozenset({"వందల", "వందలు"})
_TELUGU_SCALES = _TELUGU_THOUSAND | _TELUGU_THOUSANDS | _TELUGU_HUNDRED | _TELUGU_HUNDREDS
_TELUGU_VOCABULARY = (
    _TELUGU_ONE | _TELUGU_SCALES | _TELUGU_UNITS.keys() | _TELUGU_TEENS.keys() | _TELUGU_TENS.keys()
)
# A word that only starts like a number ("రెండున్నర", "లక్షల") makes its whole sequence unreadable.
_TELUGU_UNSUPPORTED_STEMS = tuple((_TELUGU_VOCABULARY - _TELUGU_ONE) | {"లక్ష", "కోటి", "కోట్ల", "సున్నా"})
_TELUGU_UNSUPPORTED_WORDS = frozenset({"అర", "పావు", "ముప్పావు", "మైనస్", "పాయింట్"})
_TELUGU_WORD_PATTERN = re.compile(r"[\u0C00-\u0C7F\u200D]+")
_CURRENCY_AFTER_PATTERN = re.compile(r"\s*(?:రూపాయ|₹|(?:rupees?|INR)(?![A-Za-z]))", re.IGNORECASE)


@dataclass(frozen=True)
class NumericEvalResult:
    """Multiset comparison of numeric entities. Scores are higher-is-better, in [0.0, 1.0]."""

    reference_entities: Counter[str]
    hypothesis_entities: Counter[str]
    exact_match: bool
    precision: float
    recall: float
    f1: float


def normalize_digits(text: str) -> str:
    """Convert digits of the nine supported Indic scripts to ASCII digits."""
    return text.translate(_DIGIT_TABLE)


def _canonical_decimal(number: str, power: int = 0) -> str:
    """Return ``number * 10**power`` in exact fixed-point form.

    The power goes into the exponent because Decimal multiplication would round to the active context.
    """
    decimal = Decimal(f"{number}E{power}")
    if not decimal:
        return "0"
    value = format(decimal, "f")
    return value.rstrip("0").rstrip(".") if "." in value else value


def _amount_entities(match: re.Match[str]) -> list[str]:
    integer, dot, fraction = match["number"].partition(".")
    parts = [integer]
    if _GROUPED_INTEGER_PATTERN.fullmatch(integer):
        parts = [integer.replace(",", "")]
    elif not dot and _DECIMAL_COMMA_PATTERN.fullmatch(integer):
        parts = [integer.replace(",", ".")]
    elif "," in integer:
        parts = integer.split(",")
    parts[-1] += dot + fraction
    if "-" in (match["outer_sign"], match["sign"]) or "−" in (match["outer_sign"], match["sign"]):
        parts[0] = "-" + parts[0]

    categories = ["NUM"] * len(parts)
    if match["prefix"]:
        categories[0] = "INR"
    if match["suffix"]:
        categories[-1] = "INR"
    if match["percent"]:
        categories[-1] = "PCT"

    # Currency words, percent signs and scales apply to the last number of a comma-separated list.
    scale_powers = [_SCALE_POWERS[word.lower()] for word in _SCALE_PATTERN.findall(match["scales"] or "")]
    powers = [0] * (len(parts) - 1) + [sum(scale_powers)]
    entities = [
        f"{category}:{_canonical_decimal(part, power)}" for category, part, power in zip(categories, parts, powers)
    ]
    is_increasing = scale_powers == sorted(set(scale_powers))
    return entities if is_increasing else entities[:-1]


def _telugu_below_hundred(words: list[str], allow_one: bool) -> int | None:
    units = _TELUGU_UNITS | dict.fromkeys(_TELUGU_ONE, 1) if allow_one else _TELUGU_UNITS
    if len(words) == 1:
        return (units | _TELUGU_TEENS | _TELUGU_TENS).get(words[0])
    if len(words) == 2 and words[0] in _TELUGU_TENS and words[1] in units:
        return _TELUGU_TENS[words[0]] + units[words[1]]
    return None


def _parse_telugu_number(words: list[str], before_currency: bool) -> int | None:
    """Parse ``[thousands] [hundreds] [1-99]``; return None unless every word fits.

    ``ఒక`` counts as one only before a scale word or immediately before a currency word.
    A lone unit also needs a currency word.
    """
    if len(words) == 1 and words[0] in _TELUGU_UNITS and not before_currency:
        return None

    total = 0
    rest = words
    for scale, singular, plural, largest_multiplier in (
        (1000, _TELUGU_THOUSAND, _TELUGU_THOUSANDS, 99),
        (100, _TELUGU_HUNDRED, _TELUGU_HUNDREDS, 9),
    ):
        position = next((index for index, word in enumerate(rest) if word in singular | plural), None)
        if position is None:
            continue
        word, head, rest = rest[position], rest[:position], rest[position + 1:]
        if word in singular:
            if head and head != ["ఒక"]:
                return None
            multiplier = 1
        else:
            multiplier = _telugu_below_hundred(head, allow_one=False)
            if multiplier is None or not 2 <= multiplier <= largest_multiplier:
                return None
        # "వేలు" and "వందలు" end a number; "నూట" must be followed by the rest of it.
        if (word in ("వేలు", "వందలు") and rest) or (word == "నూట" and not rest):
            return None
        total += multiplier * scale

    if rest:
        remainder = _telugu_below_hundred(rest, allow_one=before_currency)
        if remainder is None:
            return None
        total += remainder
    return total or None


def _is_telugu_number_like(word: str) -> bool:
    return (
        word in _TELUGU_VOCABULARY
        or word in _TELUGU_UNSUPPORTED_WORDS
        or word.startswith(_TELUGU_UNSUPPORTED_STEMS)
    )


def _telugu_spoken_entities(text: str) -> list[str]:
    runs: list[list[re.Match[str]]] = []
    previous_is_number = False
    for match in _TELUGU_WORD_PATTERN.finditer(text):
        is_number = _is_telugu_number_like(match.group())
        if is_number:
            # Commas and hyphens keep a run together so that it is rejected as a whole.
            if previous_is_number and re.fullmatch(r"[\s,\-]*", text[runs[-1][-1].end():match.start()]):
                runs[-1].append(match)
            else:
                runs.append([match])
        previous_is_number = is_number

    # One unknown word after a scale word ("వందల X తొమ్మిది") may be a number word we do not know.
    split_runs: set[int] = set()
    for index in range(len(runs) - 1):
        gap = text[runs[index][-1].end():runs[index + 1][0].start()]
        if (
            runs[index][-1].group() in _TELUGU_SCALES
            and re.fullmatch(r"\s*[\u0C00-\u0C7F\u200D]+\s*", gap)
            and not _CURRENCY_AFTER_PATTERN.match(gap)
        ):
            split_runs.update((index, index + 1))

    entities = []
    for index, run in enumerate(runs):
        start, end = run[0].start(), run[-1].end()
        words = [match.group() for match in run]
        if (
            index in split_runs
            or not re.fullmatch(r"[^,\-]*", text[start:end])
            or re.search(rf"{_SIGN}\s*$", text[:start])
            or (words[-1] in ("వందల", "వేల", "నూట") and re.match(r"\s*[0-9]", text[end:]))
        ):
            continue
        before_currency = bool(_CURRENCY_AFTER_PATTERN.match(text, end))
        value = _parse_telugu_number(words, before_currency)
        if value is not None:
            is_amount = before_currency or text[:start].rstrip().endswith("₹")
            entities.append(f"{'INR' if is_amount else 'NUM'}:{value}")
    return entities


def extract_numeric_entities(text: str, language: str | None = None) -> Counter[str]:
    """Count canonical numeric entities, keeping repeated values.

    Digits, scale words, dates and currency markers are recognized for any ``language``.
    Telugu spoken numbers are read when ``language`` is None or starts with ``te``. See the
    module docstring for limitations.
    """
    text = unicodedata.normalize("NFC", normalize_digits(text)).replace("\u200b", "").replace("\u200c", "")
    entities: Counter[str] = Counter()

    def take_date(match: re.Match[str]) -> str:
        month_name = match["month_second"] or match["month_first"]
        month = next(
            (
                number
                for number, pattern in enumerate(_ENGLISH_MONTHS, start=1)
                if re.fullmatch(pattern, month_name, re.IGNORECASE)
            ),
            12,
        )
        entities[f"DATE:{month:02d}-{int(match['day_first'] or match['day_second']):02d}"] += 1
        return " ; "

    def take_numeric_date(match: re.Match[str]) -> str:
        day, month = int(match["day"]), int(match["month"])
        if match["currency"] or day > _DAYS_IN_MONTH[month - 1]:
            return match.group()
        entities[f"DATE:{month:02d}-{day:02d}"] += 1
        return " ; "

    text = _DATE_PATTERN.sub(take_date, text)
    text = _NUMERIC_DATE_PATTERN.sub(take_numeric_date, text)
    for match in _AMOUNT_PATTERN.finditer(text):
        entities.update(_amount_entities(match))
    if language is None or language.lower().startswith("te"):
        entities.update(_telugu_spoken_entities(text))
    return entities


def evaluate_numeric_preservation(
    reference: str, hypothesis: str, language: str | None = None
) -> NumericEvalResult:
    """Compare the numeric entities of two texts by multiset intersection.

    If neither side has entities, the scores are 1.0; if only one side has, they are 0.0.
    Scores are rounded to four decimal places.
    """
    reference_entities = extract_numeric_entities(reference, language)
    hypothesis_entities = extract_numeric_entities(hypothesis, language)
    matches = sum((reference_entities & hypothesis_entities).values())
    if not reference_entities and not hypothesis_entities:
        precision = recall = f1 = 1.0
    elif not matches:
        precision = recall = f1 = 0.0
    else:
        precision = matches / sum(hypothesis_entities.values())
        recall = matches / sum(reference_entities.values())
        f1 = 2 * precision * recall / (precision + recall)
    return NumericEvalResult(
        reference_entities=reference_entities,
        hypothesis_entities=hypothesis_entities,
        exact_match=reference_entities == hypothesis_entities,
        precision=round(precision, 4),
        recall=round(recall, 4),
        f1=round(f1, 4),
    )
