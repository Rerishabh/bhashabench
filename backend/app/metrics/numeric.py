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

Month names:

- English in any text. All twelve native names of Hindi, Bengali, Tamil, Telugu, Marathi, Gujarati,
  Kannada, Malayalam, Punjabi and Odia only when ``language`` is that language (``hi`` or ``hi-IN``).
- The December names of the nine pilot languages are also read for every other ``language`` and for None,
  with any ending after the day, because existing results depend on it.
- Other native names must be whole words. After the day they may carry one ending listed in
  ``_MONTH_ENDINGS`` (``15 ऑगस्टला``), except May, which is too short: ``28 మేకలు`` is "28 goats".
- Native abbreviations, traditional calendar months and other endings are not read. Whole words that
  have a second meaning are (Telugu ``మార్చి`` is also "having changed").
- Spellings in ``_MONTH_NAMES`` come from the Windows and Unicode CLDR locale data. Those in
  ``_MONTH_VARIANTS_TO_REVIEW`` and all endings do not, and still need native-speaker review.
- One ``language`` applies to both texts of a comparison, so in a Hindi-Tamil pair only one side's names
  are read.

Telugu spoken numbers:

- Units, 10-19, tens, hundreds and thousands, up to 99,999, following one fixed grammar.
- This is not general Telugu number understanding. Lakh, crore, fractions, "minus" and malformed
  sequences are rejected whole, but a number word in an unlisted spelling ends the sequence, so a
  partial value can sometimes be read.
- Spoken numbers in every other language, English included, are ignored.

Other limitations:

- Years are plain numbers.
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

# January to December as given by the locale data of Windows (NLS) and its ICU library (Unicode CLDR).
# "/" separates spellings on which the two differ.
_MONTH_NAMES = {
    "hi": "जनवरी फ़रवरी/फरवरी मार्च अप्रैल मई जून जुलाई अगस्त सितंबर/सितम्बर अक्तूबर नवंबर/नवम्बर दिसंबर/दिसम्बर",
    "bn": "জানুয়ারী ফেব্রুয়ারী মার্চ এপ্রিল মে জুন জুলাই আগস্ট সেপ্টেম্বর অক্টোবর নভেম্বর ডিসেম্বর",
    "ta": "ஜனவரி பிப்ரவரி மார்ச் ஏப்ரல் மே ஜூன் ஜூலை ஆகஸ்ட் செப்டம்பர் அக்டோபர் நவம்பர் டிசம்பர்",
    "te": "జనవరి ఫిబ్రవరి మార్చి ఏప్రిల్ మే జూన్ జులై ఆగస్టు సెప్టెంబర్ అక్టోబర్ నవంబర్ డిసెంబర్",
    "mr": "जानेवारी फेब्रुवारी मार्च एप्रिल मे जून जुलै ऑगस्ट सप्टेंबर ऑक्टोबर नोव्हेंबर डिसेंबर",
    "gu": "જાન્યુઆરી ફેબ્રુઆરી માર્ચ એપ્રિલ મે જૂન જુલાઈ ઑગસ્ટ સપ્ટેમ્બર ઑક્ટોબર નવેમ્બર ડિસેમ્બર",
    "kn": (
        "ಜನವರಿ ಫೆಬ್ರವರಿ ಮಾರ್ಚ್ ಏಪ್ರಿಲ್/ಏಪ್ರೀಲ್/ಎಪ್ರಿಲ್ ಮೇ ಜೂನ್ ಜುಲೈ ಆಗಸ್ಟ್ ಸೆಪ್ಟೆಂಬರ್/ಸೆಪ್ಟಂಬರ್ ಅಕ್ಟೋಬರ್ "
        "ನವೆಂಬರ್ ಡಿಸೆಂಬರ್"
    ),
    "ml": "ജനുവരി ഫെബ്രുവരി മാർച്ച് ഏപ്രിൽ മേയ് ജൂൺ ജൂലൈ ഓഗസ്റ്റ് സെപ്റ്റംബർ ഒക്ടോബർ നവംബർ ഡിസംബർ",
    "pa": "ਜਨਵਰੀ ਫ਼ਰਵਰੀ ਮਾਰਚ ਅਪ੍ਰੈਲ ਮਈ ਜੂਨ ਜੁਲਾਈ ਅਗਸਤ ਸਤੰਬਰ ਅਕਤੂਬਰ ਨਵੰਬਰ ਦਸੰਬਰ",
    "od": (
        "ଜାନୁଆରୀ/ଜାନୁୟାରୀ ଫେବୃଆରୀ ମାର୍ଚ୍ଚ ଅପ୍ରେଲ/ଏପ୍ରିଲ୍ ମଇ/ମେ ଜୁନ/ଜୁନ୍ ଜୁଲାଇ ଅଗଷ୍ଟ ସେପ୍ଟେମ୍ବର ଅକ୍ଟୋବର "
        "ନଭେମ୍ବର ଡିସେମ୍ବର"
    ),
}
# Spellings believed to be common but absent from that locale data. They need native-speaker review.
_MONTH_VARIANTS_TO_REVIEW = {
    "hi": {10: "अक्टूबर"},
    "bn": {1: "জানুয়ারি", 2: "ফেব্রুয়ারি", 8: "আগষ্ট"},
    "ta": {2: "பெப்ரவரி", 7: "ஜுலை", 8: "ஆகஸ்டு"},
    "te": {7: "జూలై", 8: "ఆగస్ట్", 9: "సెప్టెంబరు", 10: "అక్టోబరు", 11: "నవంబరు", 12: "డిసెంబరు"},
    "gu": {7: "જુલાઇ", 8: "ઓગસ્ટ", 10: "ઓક્ટોબર"},
    "kn": {2: "ಫೆಬ್ರುವರಿ"},
    "ml": {5: "മെയ്", 8: "ആഗസ്റ്റ്"},
    "pa": {2: "ਫਰਵਰੀ"},
    "od": {2: "ଫେବ୍ରୁଆରୀ", 4: "ଏପ୍ରିଲ"},
}
# Case endings and joined postpositions ("on", "in", "of", "by", "until"). They need native-speaker review.
_MONTH_ENDINGS = {
    "bn": "ে ের র তে এ এর",
    "ta": "ில் யில் க்கு ுக்கு க்குள் ுக்குள்",
    "te": "న లో లోపు లోగా నాటికి వరకు",
    "mr": "ला त चा ची चे च्या पर्यंत पासून मध्ये",
    "gu": "ે એ ના નો ની નું ને માં થી સુધી સુધીમાં",
    "kn": "ನ ಯ ನಲ್ಲಿ ಯಲ್ಲಿ ರಂದು ವರೆಗೆ",
    "ml": "ിൽ യിൽ ിന് ന് വരെ",
    "od": "ରେ ର ରୁ",
}
_VIRAMAS = "\u094D\u09CD\u0A4D\u0ACD\u0B4D\u0BCD\u0C4D\u0CCD\u0D4D"
# Older two-part spelling of the Malayalam chillu letters.
_OLD_CHILLUS = str.maketrans({"ൺ": "ണ്\u200d", "ൻ": "ന്\u200d", "ർ": "ര്\u200d", "ൽ": "ല്\u200d", "ൾ": "ള്\u200d"})


def _native_months(language: str) -> list[tuple[str, str]]:
    """Return, for each month, a pattern of its bare names and one that also allows an ending."""
    endings = unicodedata.normalize("NFC", _MONTH_ENDINGS.get(language, "")).split()
    ending = f"(?:{'|'.join(endings)})?"
    months = []
    for number, spellings in enumerate(_MONTH_NAMES[language].split(), start=1):
        names = spellings.split("/") + _MONTH_VARIANTS_TO_REVIEW.get(language, {}).get(number, "").split()
        names = [unicodedata.normalize("NFC", name) for name in names]
        names = list(dict.fromkeys(names + [name.translate(_OLD_CHILLUS) for name in names]))
        bare = "|".join(names)
        # An ending that starts with a vowel sign replaces the final virama (ஜூன், ஜூனில்).
        stems = [f"{name[:-1]}{name[-1]}?" if name[-1] in _VIRAMAS else name for name in names]
        with_ending = "|".join([bare, *(stem + ending for stem in stems)]) if endings and number != 5 else bare
        months.append((bare, with_ending))
    return months


_NATIVE_MONTHS = {language: _native_months(language) for language in _MONTH_NAMES}

_ENGLISH_MONTH = rf"(?<![A-Za-z])(?:{'|'.join(_ENGLISH_MONTHS)})(?![A-Za-z])"
_NATIVE_MONTH = rf"(?<![{_INDIC}])(?:{_NATIVE_DECEMBER})"
_DAY = r"(?:3[01]|[12][0-9]|0?[1-9])"
_ORDINAL = r"(?:st|nd|rd|th)?"


def _date_pattern(months: list[tuple[str, str]]) -> re.Pattern[str]:
    """Match a day and a month name in either order.

    A native month may carry an ending after the day ("28 ડિસેમ્બરના"), but not before it.
    """
    bare, with_ending = (
        rf"|(?<![{_INDIC}])(?:{'|'.join(patterns)})(?![{_INDIC}])" if patterns else ""
        for patterns in ([month[0] for month in months], [month[1] for month in months])
    )
    return re.compile(
        rf"(?<![0-9.,])(?P<day_first>{_DAY}){_ORDINAL}(?![0-9])\s*(?:-\s*|of\s+)?"
        rf"(?P<month_second>{_ENGLISH_MONTH}|{_NATIVE_MONTH}{with_ending})"
        rf"|(?P<month_first>{_ENGLISH_MONTH}|{_NATIVE_MONTH}(?![{_INDIC}]){bare})\.?\s*(?:-\s*)?"
        rf"(?P<day_second>{_DAY}){_ORDINAL}(?![0-9A-Za-z]|[.,][0-9])",
        re.IGNORECASE,
    )


_DATE_PATTERNS = {language: _date_pattern(months) for language, months in _NATIVE_MONTHS.items()}
_DEFAULT_DATE_PATTERN = _date_pattern([])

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

_HINDI_ZERO = frozenset({"शून्य", "सिफ़र", "सिफर", "जीरो", "ज़ीरो"})
_HINDI_AMBIGUOUS_LONE = frozenset({"एक", "दो"})
_HINDI_CARDINALS = {
    "एक": 1, "दो": 2, "तीन": 3, "चार": 4, "पाँच": 5, "पांच": 5, "छह": 6, "छः": 6, "छे": 6,
    "सात": 7, "आठ": 8, "नौ": 9, "दस": 10, "ग्यारह": 11, "बारह": 12, "तेरह": 13, "चौदह": 14,
    "पंद्रह": 15, "पन्द्रह": 15, "सोलह": 16, "सत्रह": 17, "अठारह": 18, "अट्ठारह": 18,
    "उन्नीस": 19, "उन्निंस": 19, "बीस": 20, "इक्कीस": 21, "बाईस": 22, "तेईस": 23, "चौबीस": 24,
    "पच्चीस": 25, "छब्बीस": 26, "सत्ताईस": 27, "अट्ठाईस": 28, "अठाईस": 28, "उनतीस": 29, "उन्तीस": 29,
    "तीस": 30, "इकतीस": 31, "इकत्तीस": 31, "बत्तीस": 32, "तैंतीस": 33, "चौंतीस": 34, "पैंतीस": 35,
    "छत्तीस": 36, "सैंतीस": 37, "अड़तीस": 38, "उनतालीस": 39, "उन्तालीस": 39, "चालीस": 40,
    "इकतालीस": 41, "इकतालिस": 41, "बयालीस": 42, "तैंतालीस": 43, "तैतालीस": 43, "चौवालीस": 44,
    "चवालीस": 44, "पैंतालीस": 45, "छियालीस": 46, "सैंतालीस": 47, "अड़तालीस": 48, "उनचास": 49,
    "उन्चास": 49, "पचास": 50, "इक्यावन": 51, "इकावन": 51, "बावन": 52, "तिरपन": 53, "तिरेपन": 53,
    "चौवन": 54, "पचपन": 55, "छप्पन": 56, "सत्तावन": 57, "अट्ठावन": 58, "अठावन": 58, "उनसठ": 59,
    "साठ": 60, "इकसठ": 61, "बासठ": 62, "तिरसठ": 63, "तिरेसठ": 63, "चौंसठ": 64, "चौसठ": 64,
    "पैंसठ": 65, "छियासठ": 66, "सड़सठ": 67, "अड़सठ": 68, "उनहत्तर": 69, "सत्तर": 70,
    "इकहत्तर": 71, "बहत्तर": 72, "तिहत्तर": 73, "चौहत्तर": 74, "पचहत्तर": 75, "छिहत्तर": 76,
    "सतहत्तर": 77, "अठहत्तर": 78, "उन्यासी": 79, "उनासी": 79, "अस्सी": 80, "इक्यासी": 81,
    "इकासी": 81, "बयासी": 82, "तिरासी": 83, "चौरासी": 84, "पचासी": 85, "छियासी": 86,
    "सत्तासी": 87, "अट्ठासी": 88, "अठासी": 88, "नवासी": 89, "नब्बे": 90, "इक्यानवे": 91,
    "इक्यानबे": 91, "इकानवे": 91, "बानवे": 92, "ब्यानवे": 92, "बानबे": 92, "तिरानवे": 93,
    "तिरानबे": 93, "चौरानवे": 94, "चौरानबे": 94, "पचानवे": 95, "पचानबे": 95, "पंचानवे": 95,
    "छियानवे": 96, "छियानबे": 96, "सत्तानवे": 97, "सत्तानबे": 97, "अट्ठानवे": 98, "अट्ठानबे": 98,
    "अठानवे": 98, "निन्यानवे": 99, "निन्यानबे": 99, "निनानवे": 99,
}
_HINDI_DAY_WORDS = {word: value for word, value in _HINDI_CARDINALS.items() if 1 <= value <= 31}
_HINDI_SCALES = (
    (10_000_000, frozenset({"करोड़", "करोड"}), 99),
    (100_000, frozenset({"लाख"}), 99),
    (1000, frozenset({"हज़ार", "हजार"}), 99),
    (100, frozenset({"सौ"}), 9),
)
_HINDI_SCALE_WORDS = frozenset().union(*(words for _, words, _ in _HINDI_SCALES))
_HINDI_VOCABULARY = _HINDI_ZERO | _HINDI_CARDINALS.keys() | _HINDI_SCALE_WORDS
_HINDI_DAY_PATTERN_PART = "|".join(sorted(_HINDI_DAY_WORDS, key=len, reverse=True))
_HINDI_CURRENCY_AFTER = re.compile(
    r"\s*(?:रुप(?:ये|या|यों|ए|ैये)|₹|(?:rupees?|INR|Rs\.?)(?![A-Za-z]))",
    re.IGNORECASE,
)
_HINDI_TOKEN_PATTERN = re.compile(r"[\u0900-\u0963\u0966-\u097F\u200D]+|[0-9]+")


def _hindi_date_pattern(months: list[tuple[str, str]]) -> re.Pattern[str]:
    day_first = rf"(?<![{_INDIC}])(?P<day_word_first>{_HINDI_DAY_PATTERN_PART})(?![{_INDIC}])"
    day_second = rf"(?<![{_INDIC}])(?P<day_word_second>{_HINDI_DAY_PATTERN_PART})(?![{_INDIC}])"
    bare, with_ending = (
        rf"|(?<![{_INDIC}])(?:{'|'.join(patterns)})(?![{_INDIC}])" if patterns else ""
        for patterns in ([month[0] for month in months], [month[1] for month in months])
    )
    return re.compile(
        rf"{day_first}\s*(?:-\s*|of\s+)?(?P<month_second>{_ENGLISH_MONTH}{with_ending})"
        rf"|(?P<month_first>{_ENGLISH_MONTH}{bare})\.?\s*(?:-\s*)?{day_second}",
        re.IGNORECASE,
    )


_HINDI_DATE_PATTERN_HI = _hindi_date_pattern(_NATIVE_MONTHS["hi"])
_HINDI_DATE_PATTERN_DEFAULT = _hindi_date_pattern([])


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


def _parse_hindi_tokens(tokens: list[str], before_currency: bool) -> int | None:
    """Parse Hindi cardinal word sequences, including mixed ``एक हज़ार 499`` forms."""
    if not tokens:
        return None
    if len(tokens) == 1:
        word = tokens[0]
        if word in _HINDI_ZERO:
            return 0
        if word in _HINDI_AMBIGUOUS_LONE and not before_currency:
            return None
        if word == "सौ":
            return 100
        return _HINDI_CARDINALS.get(word)

    total = 0
    rest = tokens
    last_scale: int | None = None
    for scale, words, max_mult in _HINDI_SCALES:
        pos = next((i for i, tok in enumerate(rest) if tok in words), None)
        if pos is None:
            continue
        head, rest = rest[:pos], rest[pos + 1 :]
        if not head:
            if scale != 100:
                return None
            multiplier = 1
        elif len(head) == 1 and head[0] in _HINDI_CARDINALS and 1 <= _HINDI_CARDINALS[head[0]] <= max_mult:
            multiplier = _HINDI_CARDINALS[head[0]]
        else:
            return None
        total += multiplier * scale
        last_scale = scale

    if not rest:
        return total
    if len(rest) == 1:
        tail = rest[0]
        if tail.isdigit() and last_scale is not None and int(tail) < last_scale:
            return total + int(tail)
        if tail in _HINDI_CARDINALS and (last_scale is None or _HINDI_CARDINALS[tail] < last_scale):
            return total + _HINDI_CARDINALS[tail]
    return None


def _extract_hindi_spoken_entities(text: str) -> tuple[str, Counter[str]]:
    """Extract Hindi number-word entities (and mixed word+digit scales) and mask consumed spans."""
    tokens = list(_HINDI_TOKEN_PATTERN.finditer(text))
    runs: list[list[re.Match[str]]] = []
    for tok in tokens:
        word = tok.group()
        is_hindi_word = word in _HINDI_VOCABULARY
        is_trailing_digits = word.isdigit() and runs and runs[-1][-1].group() in _HINDI_SCALE_WORDS
        if not (is_hindi_word or is_trailing_digits):
            continue
        if runs and re.fullmatch(r"\s*", text[runs[-1][-1].end() : tok.start()]):
            # Do not merge a standalone cardinal after another standalone cardinal (e.g. "पाँच दस").
            prev_word = runs[-1][-1].group()
            if prev_word in _HINDI_SCALE_WORDS or word in _HINDI_SCALE_WORDS:
                runs[-1].append(tok)
                continue
        if is_hindi_word:
            runs.append([tok])

    found: Counter[str] = Counter()
    spans: list[tuple[int, int]] = []
    for run in runs:
        start, end = run[0].start(), run[-1].end()
        if re.search(rf"{_SIGN}\s*$", text[:start]):
            continue
        words = [m.group() for m in run]
        currency_match = _HINDI_CURRENCY_AFTER.match(text, end)
        prefix_currency = bool(re.search(rf"{_CURRENCY_PREFIX}\s*$", text[:start]))
        before_currency = bool(currency_match or prefix_currency)
        value = _parse_hindi_tokens(words, before_currency)
        if value is None:
            continue
        category = "INR" if before_currency else "NUM"
        found[f"{category}:{value}"] += 1
        span_end = currency_match.end() if currency_match else end
        spans.append((start, span_end))

    if not spans:
        return text, found
    parts = []
    cursor = 0
    for start, end in spans:
        parts.append(text[cursor:start])
        parts.append(" ; ")
        cursor = end
    parts.append(text[cursor:])
    return "".join(parts), found


def _month_number(name: str, native_months: list[tuple[str, str]]) -> int:
    for number, pattern in enumerate(_ENGLISH_MONTHS, start=1):
        if re.fullmatch(pattern, name, re.IGNORECASE):
            return number
    for number, (_, pattern) in enumerate(native_months, start=1):
        if re.fullmatch(pattern, name):
            return number
    return 12  # Only the December names shared by every language are left.


def extract_numeric_entities(text: str, language: str | None = None) -> Counter[str]:
    """Count canonical numeric entities, keeping repeated values.

    Digits, scale words, numeric and English dates and currency markers are recognized for any
    ``language``. Native month names need their own ``language``. Telugu spoken numbers are read
    when ``language`` is None or starts with ``te``. See the module docstring for limitations.
    """
    month_language = re.split("[-_]", (language or "").lower())[0]
    native_months = _NATIVE_MONTHS.get(month_language, [])
    text = unicodedata.normalize("NFC", normalize_digits(text)).replace("\u200b", "").replace("\u200c", "")
    entities: Counter[str] = Counter()

    def take_date(match: re.Match[str]) -> str:
        month = _month_number(match["month_second"] or match["month_first"], native_months)
        entities[f"DATE:{month:02d}-{int(match['day_first'] or match['day_second']):02d}"] += 1
        return " ; "

    def take_numeric_date(match: re.Match[str]) -> str:
        day, month = int(match["day"]), int(match["month"])
        if match["currency"] or day > _DAYS_IN_MONTH[month - 1]:
            return match.group()
        entities[f"DATE:{month:02d}-{day:02d}"] += 1
        return " ; "

    def take_hindi_date(match: re.Match[str]) -> str:
        day = _HINDI_DAY_WORDS[match["day_word_first"] or match["day_word_second"]]
        month = _month_number(match["month_second"] or match["month_first"], native_months)
        if day > _DAYS_IN_MONTH[month - 1]:
            return match.group()
        entities[f"DATE:{month:02d}-{day:02d}"] += 1
        return " ; "

    text = _DATE_PATTERNS.get(month_language, _DEFAULT_DATE_PATTERN).sub(take_date, text)
    if language is None or month_language == "hi":
        hindi_date_pattern = _HINDI_DATE_PATTERN_HI if month_language == "hi" else _HINDI_DATE_PATTERN_DEFAULT
        text = hindi_date_pattern.sub(take_hindi_date, text)
    text = _NUMERIC_DATE_PATTERN.sub(take_numeric_date, text)
    if language is None or month_language == "hi":
        text, hindi_entities = _extract_hindi_spoken_entities(text)
        entities.update(hindi_entities)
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
