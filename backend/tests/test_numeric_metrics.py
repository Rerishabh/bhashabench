from collections import Counter
from dataclasses import FrozenInstanceError
from decimal import localcontext
import json

import pytest

from app.metrics.evaluator import evaluate_pair, numeric_accuracy
from app.metrics.numeric import (
    evaluate_numeric_preservation,
    extract_numeric_entities,
    normalize_digits,
)


def entities(text, language=None):
    return dict(extract_numeric_entities(text, language))


@pytest.mark.parametrize(
    "digits",
    [
        "०१२३४५६७८९",  # Devanagari
        "০১২৩৪৫৬৭৮৯",  # Bengali
        "૦૧૨૩૪૫૬૭૮૯",  # Gujarati
        "೦೧೨೩೪೫೬೭೮೯",  # Kannada
        "൦൧൨൩൪൫൬൭൮൯",  # Malayalam
        "୦୧୨୩୪୫୬୭୮୯",  # Odia
        "੦੧੨੩੪੫੬੭੮੯",  # Gurmukhi
        "௦௧௨௩௪௫௬௭௮௯",  # Tamil
        "౦౧౨౩౪౫౬౭౮౯",  # Telugu
    ],
)
def test_indic_digits(digits):
    assert normalize_digits(f"a-{digits} ₹.") == "a-0123456789 ₹."
    assert entities(f"-{digits[1]},{digits[4]}{digits[9]}{digits[9]}") == {"NUM:-1499": 1}


@pytest.mark.parametrize(
    "month",
    ["ডিসেম্বর", "டிசம்பர்", "డిసెంబర్", "डिसेंबर", "ડિસેમ્બર", "ಡಿಸೆಂಬರ್", "ഡിസംബർ", "ਦਸੰਬਰ", "ଡିସେମ୍ବର"],
)
def test_native_december_aliases_in_both_orders(month):
    assert entities(f"28 {month}") == {"DATE:12-28": 1}
    assert entities(f"{month} 28") == {"DATE:12-28": 1}


@pytest.mark.parametrize(
    "number, names",
    list(enumerate(
        [
            "January Jan", "February Feb", "March Mar", "April Apr", "May May", "June Jun",
            "July Jul", "August Aug", "September Sept Sep", "October Oct", "November Nov", "December Dec",
        ],
        start=1,
    )),
)
def test_english_months_and_abbreviations(number, names):
    for name in names.split():
        assert entities(f"on 5 {name}") == {f"DATE:{number:02d}-05": 1}


@pytest.mark.parametrize(
    "text", ["28 December", "December 28", "28th Dec", "Dec. 28th", "28 of December", "28-Dec", "December-28"]
)
def test_date_order_and_format_equivalence(text):
    assert entities(text) == {"DATE:12-28": 1}


def test_reordered_dates_match():
    result = evaluate_numeric_preservation("28 ডিসেম্বর and 1 Jan", "January 1, ডিসেম্বর 28")

    assert result.exact_match
    assert result.f1 == 1.0


@pytest.mark.parametrize(
    "text, expected",
    [
        ("32 December", {"NUM:32": 1}),
        ("December 0", {"NUM:0": 1}),
        ("28/12/2026", {"NUM:28": 1, "NUM:12": 1, "NUM:2026": 1}),
        ("December 2026", {"NUM:2026": 1}),
        ("5 may arrive", {"NUM:5": 1}),
        ("December 28, 2026", {"DATE:12-28": 1, "NUM:2026": 1}),
    ],
)
def test_invalid_and_unsupported_dates(text, expected):
    assert entities(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "₹1499", "₹ 1,499", "1499₹", "Rs 1499", "Rs.1499", "INR 1499", "1499 INR", "1499 rupees", "1 rupee",
        "1499 টাকা", "1499 ரூபாய்", "1499 రూపాయలు", "1499 रुपये", "1499 રૂપિયા", "1499 ರೂಪಾಯಿ",
        "1499 രൂപയാണ്", "1499 ਰੁਪਏ", "1499 ଟଙ୍କା",
    ],
)
def test_currency_symbol_and_words(text):
    expected = "INR:1" if text == "1 rupee" else "INR:1499"

    assert entities(text) == {expected: 1}


def test_currency_symbol_belongs_to_the_following_number():
    assert entities("order 28 ₹1499") == {"NUM:28": 1, "INR:1499": 1}


@pytest.mark.parametrize(
    "text, expected",
    [
        ("1,499", "NUM:1499"),
        ("1,23,456.50", "NUM:123456.5"),
        ("1,234,567", "NUM:1234567"),
        ("1499.00", "NUM:1499"),
        ("19.90", "NUM:19.9"),
        (".50", "NUM:0.5"),
        ("-0.00", "NUM:0"),
        ("+5", "NUM:5"),
    ],
)
def test_separators_and_decimal_canonicalization(text, expected):
    assert entities(text) == {expected: 1}


@pytest.mark.parametrize(
    "text, expected",
    [
        ("1,5", {"NUM:1.5": 1}),
        ("-1,50", {"NUM:-1.5": 1}),
        ("1234,50", {"NUM:1234.5": 1}),
        ("0,500", {"NUM:0.5": 1}),
        ("₹1,5", {"INR:1.5": 1}),
        ("1,5%", {"PCT:1.5": 1}),
        ("१,५", {"NUM:1.5": 1}),
        ("1,25,000", {"NUM:125000": 1}),
        ("1.50", {"NUM:1.5": 1}),
        ("1,499.50", {"NUM:1499.5": 1}),
    ],
)
def test_decimal_commas_and_grouping(text, expected):
    assert entities(text) == expected


@pytest.mark.parametrize(
    "text, expected",
    [
        ("1, 5", {"NUM:1": 1, "NUM:5": 1}),
        ("1,2,3", {"NUM:1": 1, "NUM:2": 1, "NUM:3": 1}),
        ("1234,567", {"NUM:1234": 1, "NUM:567": 1}),
        ("1,5000", {"NUM:1": 1, "NUM:5000": 1}),
        ("1,5.5", {"NUM:1": 1, "NUM:5.5": 1}),
    ],
)
def test_other_commas_separate_numbers(text, expected):
    assert entities(text) == expected


@pytest.mark.parametrize(
    "text, expected",
    [
        ("₹5 lakh", "INR:500000"),
        ("₹5 lakhs", "INR:500000"),
        ("₹5 lac", "INR:500000"),
        ("₹5 LACS", "INR:500000"),
        ("₹5lakh", "INR:500000"),
        ("₹5-lakh", "INR:500000"),
        ("₹500000", "INR:500000"),
        ("₹5,00,000", "INR:500000"),
        ("5 lakh rupees", "INR:500000"),
        ("₹5 crore", "INR:50000000"),
        ("₹5 crores", "INR:50000000"),
        ("₹5 hundred", "INR:500"),
        ("₹5 thousand", "INR:5000"),
        ("₹5 million", "INR:5000000"),
        ("₹5 billion", "INR:5000000000"),
        ("5 lakh", "NUM:500000"),
        ("2 hundred percent", "PCT:200"),
        ("₹1.25 lakh", "INR:125000"),
        ("₹1,5 lakh", "INR:150000"),
        ("₹0 crore", "INR:0"),
        ("-₹5 lakh", "INR:-500000"),
        ("₹-5 lakh", "INR:-500000"),
        ("-0 lakh", "NUM:0"),
        ("₹5 lakh crore", "INR:5000000000000"),
        ("5 hundred thousand", "NUM:500000"),
    ],
)
def test_scale_words_after_digits(text, expected):
    assert entities(text) == {expected: 1}


@pytest.mark.parametrize(
    "text, expected",
    [
        ("5 लाख रुपये", "INR:500000"),
        ("₹5 लाख।", "INR:500000"),
        ("₹५ करोड़", "INR:50000000"),
        ("₹5 करोड", "INR:50000000"),
        ("5 कोटी रुपये", "INR:50000000"),
        ("₹5 লাখ", "INR:500000"),
        ("5 লক্ষ টাকা", "INR:500000"),
        ("5 কোটি টাকা", "INR:50000000"),
        ("₹5 લાખ", "INR:500000"),
        ("5 કરોડ રૂપિયા", "INR:50000000"),
        ("5 ಲಕ್ಷ ರೂಪಾಯಿ", "INR:500000"),
        ("5 ಕೋಟಿ ರೂಪಾಯಿ", "INR:50000000"),
        ("5 ലക്ഷം രൂപ", "INR:500000"),
        ("5 കോടി രൂപ", "INR:50000000"),
        ("5 லட்சம் ரூபாய்", "INR:500000"),
        ("5 கோடி ரூபாய்", "INR:50000000"),
        ("₹5 లక్ష", "INR:500000"),
        ("5 లక్షల రూపాయలు", "INR:500000"),
        ("5 కోట్ల రూపాయలు", "INR:50000000"),
        ("5 ਲੱਖ ਰੁਪਏ", "INR:500000"),
        ("5 ਕਰੋੜ ਰੁਪਏ", "INR:50000000"),
        ("5 ଲକ୍ଷ ଟଙ୍କା", "INR:500000"),
        ("5 କୋଟି ଟଙ୍କା", "INR:50000000"),
    ],
)
def test_native_lakh_and_crore_after_digits(text, expected):
    assert entities(text) == {expected: 1}


def test_scaled_amounts_match_only_the_same_value():
    assert evaluate_numeric_preservation("₹5 lakh", "₹500000").exact_match
    assert evaluate_numeric_preservation("₹5 lakh", "5 लाख रुपये").exact_match
    for other in ("₹5 crore", "₹5", "-₹5 lakh", "5 lakh"):
        assert evaluate_numeric_preservation("₹5 lakh", other).f1 == 0.0


def test_scaling_is_exact_under_any_context():
    with localcontext() as context:
        context.prec = 5
        assert entities("₹1.2345678901234567890123456789012345 lakh") == {
            "INR:123456.78901234567890123456789012345": 1
        }
        assert entities("1234567890123456789 crore") == {"NUM:12345678901234567890000000": 1}


@pytest.mark.parametrize(
    "text, expected",
    [
        # Words that only start like a scale, and unsupported abbreviations.
        ("5 lakhpati", {"NUM:5": 1}),
        ("5 millionaires", {"NUM:5": 1}),
        ("5 hundredth", {"NUM:5": 1}),
        ("5 లక్ష్యాలు", {"NUM:5": 1}),
        ("5 cr", {"NUM:5": 1}),
        # A scale word needs digits directly before it, and applies once.
        ("lakh", {}),
        ("5 people, lakh", {"NUM:5": 1}),
        ("₹5 lakh lakh", {}),
        ("₹5 crore thousand", {}),
        # Parts are neither added up nor distributed over a range.
        ("5 lakh 50 thousand", {"NUM:500000": 1, "NUM:50000": 1}),
        ("5-10 lakh", {"NUM:5": 1, "NUM:1000000": 1}),
    ],
)
def test_unsupported_scale_constructions(text, expected):
    assert entities(text) == expected


@pytest.mark.parametrize(
    "text, expected",
    [
        ("28/12", "DATE:12-28"),
        ("28-12", "DATE:12-28"),
        ("२८/१२", "DATE:12-28"),
        ("on 28/12.", "DATE:12-28"),
        ("తేదీ:28-12న", "DATE:12-28"),
        ("31/01", "DATE:01-31"),
        ("29/02", "DATE:02-29"),
    ],
)
def test_numeric_dates(text, expected):
    assert entities(text) == {expected: 1}


def test_numeric_dates_match_named_months():
    result = evaluate_numeric_preservation("28 December ₹1499", "28/12 ₹1,499")

    assert result.hypothesis_entities == Counter({"DATE:12-28": 1, "INR:1499": 1})
    assert result.exact_match


@pytest.mark.parametrize(
    "text",
    [
        # Impossible dates.
        "32/12", "28/13", "00/12", "28/00", "30/02", "31-04",
        # Ambiguous order, and month first.
        "03/04", "12-12", "12/28",
        # Other uses of the same characters.
        "24/7", "28/12/2026", "28-12-26", "98765-43210", "10:30-11:30", "₹28-12", "Rs. 28-12", "28-12%",
        "28-12 rupees", "28-12 lakh", "B28-12", "1.28/12", "28 / 12",
    ],
)
def test_numbers_that_are_not_read_as_dates(text):
    result = extract_numeric_entities(text)

    assert not any(key.startswith("DATE:") for key in result)
    assert sum(result.values()) >= 2


def test_ambiguous_date_is_not_matched_to_either_reading():
    assert entities("03/04") == {"NUM:3": 1, "NUM:4": 1}
    assert evaluate_numeric_preservation("3 April", "03/04").f1 == 0.0
    assert evaluate_numeric_preservation("4 March", "03/04").f1 == 0.0


def test_hyphen_between_digits_is_not_a_sign():
    assert entities("98765-43210") == {"NUM:98765": 1, "NUM:43210": 1}


@pytest.mark.parametrize("text", ["-₹1499", "₹-1499", "₹ -1,499", "-1499 rupees", "−₹ 1499", "Rs.-1499"])
def test_negative_amounts(text):
    assert entities(text) == {"INR:-1499": 1}
    result = evaluate_numeric_preservation("₹1499", text)
    assert not result.exact_match
    assert result.f1 == 0.0


def test_large_decimals_keep_every_digit_under_any_context():
    number = "123456789012345678901234567890.123456789012345678901234567891"
    with localcontext() as context:
        context.prec = 5
        assert entities(number + "000") == {f"NUM:{number}": 1}
        assert not evaluate_numeric_preservation(number, number[:-1] + "2").exact_match


@pytest.mark.parametrize("text", ["15%", "15 %", "15 percent", "15 per cent"])
def test_percentage_is_not_a_plain_number(text):
    assert entities(text) == {"PCT:15": 1}
    assert evaluate_numeric_preservation(text, "15").f1 == 0.0


def test_duplicates_use_multiset_matching():
    result = evaluate_numeric_preservation("5, 5 and 7", "5 and 7")

    assert result.reference_entities == Counter({"NUM:5": 2, "NUM:7": 1})
    assert (result.precision, result.recall, result.f1) == (1.0, 0.6667, 0.8)
    assert not result.exact_match


def test_no_entities_on_either_side():
    result = evaluate_numeric_preservation("hello", "नमस्ते")

    assert (result.exact_match, result.precision, result.recall, result.f1) == (True, 1.0, 1.0, 1.0)


@pytest.mark.parametrize("reference, hypothesis", [("₹5", "none"), ("none", "₹5")])
def test_entities_on_one_side_only(reference, hypothesis):
    result = evaluate_numeric_preservation(reference, hypothesis)

    assert (result.exact_match, result.precision, result.recall, result.f1) == (False, 0.0, 0.0, 0.0)


def test_different_amount_reduces_f1():
    result = evaluate_numeric_preservation("28 December ₹1499", "28 December ₹1949")

    assert (result.precision, result.recall, result.f1) == (0.5, 0.5, 0.5)


def test_result_is_frozen():
    with pytest.raises(FrozenInstanceError):
        evaluate_numeric_preservation("1", "1").f1 = 0.0


@pytest.mark.parametrize(
    "text, expected",
    [
        ("ఒక వెయ్యి నాలుగు వందల తొంభై తొమ్మిది రూపాయలు", "INR:1499"),
        ("వెయ్యి రూపాయలు", "INR:1000"),
        ("ఇరవై ఐదు వేల రూపాయలు", "INR:25000"),
        ("రెండు వేలు", "NUM:2000"),
        ("ఒక వంద రూపాయలు", "INR:100"),
        ("నాలుగు వందల రూపాయలు", "INR:400"),
        ("నూట యాభై రూపాయలు", "INR:150"),
        ("ఐదు రూపాయలు", "INR:5"),
        ("ఒక రూపాయి", "INR:1"),
        ("పదిహేను రూపాయలు", "INR:15"),
        ("తొంభై తొమ్మిది రూపాయలు", "INR:99"),
        ("తొంభై రూపాయలు", "INR:90"),
        ("₹ ఐదు వందలు", "INR:500"),
        ("తొంభై తొమ్మిది వేల తొమ్మిది వందల తొంభై తొమ్మిది రూపాయలు", "INR:99999"),
    ],
)
@pytest.mark.parametrize("language", ["te-IN", None])
def test_telugu_spoken_numbers(text, expected, language):
    assert entities(text, language) == {expected: 1}


@pytest.mark.parametrize(
    "text",
    [
        # Articles and units with neither a scale word nor a currency word.
        "ఒక ఆర్డర్",
        "మొత్తం ఒక",
        "రెండు పుస్తకాలు",
        # Malformed combinations: no part of them may be read.
        "ఒక రెండు రూపాయలు",
        "ఐదు ఇరవై రూపాయలు",
        "ఇరవై ముప్పై రూపాయలు",
        "ఐదు, ఆరు రూపాయలు",
        "రెండు వెయ్యి రూపాయలు",
        "వందల రూపాయలు",
        "పదిహేను వందలు",
        "ఐదు వందలు ఇరవై రూపాయలు",
        # Invalid scale ordering.
        "ఐదు వందల రెండు వేల రూపాయలు",
        "వంద వెయ్యి రూపాయలు",
        "వెయ్యి వెయ్యి రూపాయలు",
        # Unsupported words next to supported ones.
        "రెండు లక్షల ఐదు వేల రూపాయలు",
        "రెండున్నర వేల రూపాయలు",
        "మైనస్ ఐదు వందల రూపాయలు",
        "నాలుగు వందల మరియు ఇరవై రూపాయలు",
        "-ఐదు వందల రూపాయలు",
        # Scales above the supported maximum.
        "ఐదు లక్షల రూపాయలు",
        "ఒక లక్ష రూపాయలు",
        "రెండు కోట్ల రూపాయలు",
        "వంద వేల రూపాయలు",
    ],
)
def test_telugu_rejected_sequences(text):
    assert entities(text, "te-IN") == {}


def test_telugu_article_before_digits_is_ignored():
    assert entities("మొత్తం ఒక 1,499 రూపాయలు", "te-IN") == {"INR:1499": 1}


def test_telugu_words_are_not_read_for_another_language():
    assert entities("ఐదు వందల రూపాయలు", "hi-IN") == {}


@pytest.mark.parametrize("text", ["पंद्रह सौ रुपये", "एक हज़ार चार सौ निन्यानवे रुपये", "पांच रुपये"])
def test_hindi_spoken_numbers_stay_unparsed(text):
    assert entities(text, "hi-IN") == {}
    assert entities(text) == {}


def test_pilot_style_sentence():
    reference = "మీ order 28 December న deliver అవుతుంది, మొత్తం 1499 రూపాయలు."
    hypothesis = (
        "మీ ఆర్డర్ డిసెంబర్ 28న డెలివర్ అవుతుంది. మొత్తం ఒక వెయ్యి నాలుగు వందల తొంభై తొమ్మిది రూపాయలు."
    )

    result = evaluate_numeric_preservation(reference, hypothesis, "te-IN")

    assert result.reference_entities == result.hypothesis_entities == Counter({"DATE:12-28": 1, "INR:1499": 1})
    assert result.exact_match


NUMERIC_FIELDS = {
    "numeric_precision", "numeric_recall", "numeric_f1", "numeric_exact_match", "numeric_reference_entities",
    "numeric_hypothesis_entities",
}


def test_evaluate_pair_adds_numeric_fields_when_given_a_language():
    arguments = ("Kal Delhi mein ₹5 lakh do", "कल Delhi में ₹5 crore दो", ["Delhi"], ["Delhi", "Pune"])
    base = evaluate_pair(*arguments)
    result = evaluate_pair(*arguments, language="hi-IN")

    assert set(base) == {"wer", "cer", "numeric_accuracy", "entity_accuracy", "code_switch_accuracy"}
    assert set(result) == set(base) | NUMERIC_FIELDS
    assert {key: result[key] for key in base} == base
    assert all(type(result[key]) is type(base[key]) for key in base)
    assert result["numeric_accuracy"] == numeric_accuracy(*arguments[:2]) == 1.0
    assert (result["numeric_precision"], result["numeric_recall"], result["numeric_f1"]) == (0.0, 0.0, 0.0)
    assert result["numeric_exact_match"] is False
    assert result["numeric_reference_entities"] == {"INR:500000": 1}
    assert result["numeric_hypothesis_entities"] == {"INR:50000000": 1}
    assert json.loads(json.dumps(result)) == result


@pytest.mark.parametrize("language, expected", [("te-IN", 1.0), ("hi-IN", 0.0), ("ta-IN", 0.0)])
def test_evaluate_pair_reads_telugu_words_only_for_telugu(language, expected):
    result = evaluate_pair("1499 రూపాయలు", "వెయ్యి నాలుగు వందల తొంభై తొమ్మిది రూపాయలు", language=language)

    assert result["numeric_f1"] == expected
    assert result["numeric_exact_match"] is (expected == 1.0)
    assert result["numeric_hypothesis_entities"] == ({"INR:1499": 1} if expected else {})


@pytest.mark.parametrize(
    "reference, hypothesis, score", [("", "", 1.0), ("₹5", "", 0.0), ("", "₹5", 0.0), ("hello", "", 1.0)]
)
def test_evaluate_pair_numeric_fields_for_empty_text(reference, hypothesis, score):
    result = evaluate_pair(reference, hypothesis, language="en-IN")

    assert result["numeric_precision"] == result["numeric_recall"] == result["numeric_f1"] == score
    assert result["numeric_exact_match"] is (score == 1.0)
