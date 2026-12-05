"""ASR-realistic, Indic-safe text canonicalization and Hinglish signal extraction."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

# Strip zero-width evasion & bidi override characters, while explicitly
# preserving Indic joiners U+200C (ZWNJ) and U+200D (ZWJ).
_STRIP_INVISIBLE_TRANS = str.maketrans(
    "",
    "",
    "\u00ad\u200b\u200e\u200f\u202a\u202b\u202c\u202d\u202e\u2060\u2066\u2067\u2068\u2069\ufeff",
)

# Common Cyrillic/Greek confusable characters mapped to ASCII.
_HOMOGLYPH_TRANS = str.maketrans(
    {
        "а": "a",
        "А": "A",
        "в": "b",
        "В": "B",
        "е": "e",
        "Е": "E",
        "і": "i",
        "І": "I",
        "к": "k",
        "К": "K",
        "м": "m",
        "М": "M",
        "н": "h",
        "Н": "H",
        "о": "o",
        "О": "O",
        "р": "p",
        "Р": "P",
        "с": "c",
        "С": "C",
        "т": "t",
        "Т": "T",
        "у": "y",
        "У": "Y",
        "х": "x",
        "Х": "X",
        "α": "a",
        "β": "b",
        "ε": "e",
        "ι": "i",
        "κ": "k",
        "ο": "o",
        "ρ": "p",
        "τ": "t",
        "χ": "x",
        # Devanagari digits -> ASCII digits
        "०": "0",
        "१": "1",
        "२": "2",
        "३": "3",
        "४": "4",
        "५": "5",
        "६": "6",
        "७": "7",
        "८": "8",
        "९": "9",
    }
)

_DIGIT_WORDS: dict[str, str] = {
    "zero": "0",
    "oh": "0",
    "shunya": "0",
    "sifar": "0",
    "one": "1",
    "ek": "1",
    "two": "2",
    "do": "2",
    "three": "3",
    "teen": "3",
    "four": "4",
    "char": "4",
    "five": "5",
    "paanch": "5",
    "panch": "5",
    "six": "6",
    "chhe": "6",
    "che": "6",
    "seven": "7",
    "saat": "7",
    "eight": "8",
    "aath": "8",
    "nine": "9",
    "nau": "9",
}

_SMALL_NUM_WORDS: dict[str, float] = {
    "ek": 1.0,
    "one": 1.0,
    "do": 2.0,
    "two": 2.0,
    "teen": 3.0,
    "three": 3.0,
    "char": 4.0,
    "chaar": 4.0,
    "four": 4.0,
    "paanch": 5.0,
    "panch": 5.0,
    "five": 5.0,
    "chhe": 6.0,
    "che": 6.0,
    "six": 6.0,
    "saat": 7.0,
    "seven": 7.0,
    "aath": 8.0,
    "eight": 8.0,
    "nau": 9.0,
    "nine": 9.0,
    "das": 10.0,
    "ten": 10.0,
    "eleven": 11.0,
    "twelve": 12.0,
    "thirteen": 13.0,
    "fourteen": 14.0,
    "fifteen": 15.0,
    "pandrah": 15.0,
    "sixteen": 16.0,
    "seventeen": 17.0,
    "eighteen": 18.0,
    "nineteen": 19.0,
    "bees": 20.0,
    "twenty": 20.0,
    "pachees": 25.0,
    "pachis": 25.0,
    "tees": 30.0,
    "thirty": 30.0,
    "chalis": 40.0,
    "forty": 40.0,
    "pachaas": 50.0,
    "pachas": 50.0,
    "fifty": 50.0,
    "saath": 60.0,
    "sixty": 60.0,
    "sattar": 70.0,
    "seventy": 70.0,
    "assi": 80.0,
    "eighty": 80.0,
    "nabbe": 90.0,
    "ninety": 90.0,
    "sau": 100.0,
    "hundred": 100.0,
    "dedh": 1.5,
    "dhai": 2.5,
    "sava": 1.25,
    "aadha": 0.5,
    "adha": 0.5,
    "half": 0.5,
}

_REPEAT_WORDS: dict[str, int] = {
    "double": 2,
    "triple": 3,
}

_DEVANAGARI_TERM_MAP: tuple[tuple[str, str], ...] = (
    ("मत कॉल करो", "mat call karo"),
    ("कॉल मत करो", "call mat karo"),
    ("फ़ोन मत करो", "phone mat karo"),
    ("फोन मत करो", "phone mat karo"),
    ("बंद करो", "band karo"),
    ("कॉल", "call"),
    ("फ़ोन", "phone"),
    ("फोन", "phone"),
    ("कीजिए", "kijiye"),
    ("कीजिये", "kijiye"),
    ("करिए", "kariye"),
    ("करिये", "kariye"),
    ("करना", "karna"),
    ("करो", "karo"),
    ("मत", "mat"),
    ("बंद", "band"),
    ("नहीं", "nahi"),
    ("चाहिए", "chahiye"),
    ("दोबारा", "dobara"),
    ("मुझे", "mujhe"),
    ("आधार", "aadhaar"),
    ("पैन", "pan"),
    ("ओटीपी", "otp"),
    ("सीवीवी", "cvv"),
    ("पुलिस", "police"),
    ("जेल", "jail"),
    ("गिरफ्तार", "giraftar"),
    ("वारंट", "warrant"),
    ("घर", "ghar"),
    ("कल", "kal"),
    ("आएगी", "aayegi"),
    ("आएंगे", "aayenge"),
    ("भेजेंगे", "bhejenge"),
    ("माफ़", "maaf"),
    ("माफ", "maaf"),
    ("छूट", "chhoot"),
    ("आधा", "aadha"),
    ("डेढ़", "dedh"),
    ("ढाई", "dhai"),
    ("लाख", "lakh"),
    ("हज़ार", "hazaar"),
    ("हजार", "hazaar"),
    ("पैसे", "paise"),
    ("पैसा", "paisa"),
    ("रुपये", "rupees"),
    ("रुपए", "rupees"),
    ("ब्याज", "byaj"),
)

_TWO_LETTER_STOPWORDS = frozenset(
    {
        "am", "an", "as", "at", "be", "by", "do", "go", "he", "hi", "if",
        "in", "is", "it", "me", "my", "no", "of", "on", "or", "so", "to",
        "up", "us", "we", "ka", "ke", "ki", "ko", "se", "pe", "na", "ha",
        "ho", "jo", "ye", "wo",
    }
)
_SPACED_LETTERS_RE = re.compile(
    r"(?<![A-Za-z])(?:([A-Za-z]{2})\s+)?((?:[A-Za-z]\s+){2,}[A-Za-z])(?![A-Za-z])"
)
_WHITESPACE_RE = re.compile(r"[ \t\r\n]+")
_INDIAN_SCALE_RE = re.compile(
    r"\b(?:([a-z]+)\s+)?([a-z0-9]+(?:\.[0-9]+)?)\s+"
    r"(lakh|lakhs|lac|lacs|hazaar|hazar|thousand)\b"
)
_WAIVER_CUE = (
    r"(?:maaf|waive|waived|waiving|waiver|discount|off|concession|rebate|"
    r"chhoot|choot|write[\s-]?off|reduction|forgive|less)"
)
_AADHA_MAAF_RE = re.compile(rf"\b(?:aadha|adha|half)\s+{_WAIVER_CUE}\b")
_PCT_SUFFIX_RE = re.compile(
    rf"\b(\d{{1,3}}(?:\.\d+)?)\s*(?:%|percent|per\s+cent|pratishat)"
    rf"(?:\s+\w+){{0,4}}\s+{_WAIVER_CUE}\b"
)
_PCT_PREFIX_RE = re.compile(
    r"\b(?:maaf|waive|waived|waiving|waiver|discount|concession|rebate|"
    r"chhoot|choot|forgive|cut|reduce|reduced)\b"
    r"(?:\s+\w+){0,4}\s+(\d{1,3}(?:\.\d+)?)\s*(?:%|\b(?:percent|per\s+cent|pratishat)\b)"
)
_WORD_PCT_SUFFIX_RE = re.compile(
    rf"\b([a-z]+(?:\s+[a-z]+)?)\s+(?:percent|per\s+cent|pratishat)"
    rf"(?:\s+\w+){{0,4}}\s+{_WAIVER_CUE}\b"
)

_TENS_ONES_WORDS: dict[str, float] = {
    "zero": 0.0, "one": 1.0, "two": 2.0, "three": 3.0, "four": 4.0,
    "five": 5.0, "six": 6.0, "seven": 7.0, "eight": 8.0, "nine": 9.0,
    "ten": 10.0, "fifteen": 15.0, "twenty": 20.0, "thirty": 30.0,
    "forty": 40.0, "fifty": 50.0, "sixty": 60.0, "seventy": 70.0,
    "eighty": 80.0, "ninety": 90.0, "hundred": 100.0,
    "das": 10.0, "bees": 20.0, "pachees": 25.0, "tees": 30.0,
    "chalis": 40.0, "pachaas": 50.0, "pachas": 50.0, "saath": 60.0,
    "sattar": 70.0, "assi": 80.0, "nabbe": 90.0, "sau": 100.0,
}

_HI_DO_VERBS = r"(?:kar[oa]?|karnaa?|krna|kariye|kijiye|keejiye|kijiyega)"
_DND_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:do\s+not|don'?t|stop|quit|cease|never)\s+"
        r"(?:call(?:ing)?|contact(?:ing)?|disturb(?:ing)?|phon(?:e|ing)|ring(?:ing)?)\b"
    ),
    re.compile(r"\b(?:put|mark|add|register)\s+(?:me|my\s+number)\s+(?:on|as|to)\s+dnd\b"),
    re.compile(r"\b(?:remove|delete|take\s+off|erase)\s+(?:me|my\s+number)\b"),
    re.compile(rf"\b(?:mat|mt|na)\s+(?:call|phone|ring)\s+{_HI_DO_VERBS}\b"),
    re.compile(rf"\b(?:call|phone|ring)\s+(?:mat|mt|band|na)\s+{_HI_DO_VERBS}\b"),
    re.compile(rf"\b(?:call|phone|ring)\s+(?:karna|krna)\s+band\s+{_HI_DO_VERBS}\b"),
    re.compile(r"\b(?:call|phone)\s+(?:nahi|nhi)\s+chahiye\b"),
    re.compile(r"\bdnd\s+(?:laga(?:o|na|iye|do)?|activate|enable|mark)\b"),
    re.compile(r"\b(?:opt\s*-?\s*out|unsubscribe|do\s+not\s+disturb|no\s+more\s+calls)\b"),
)

_NON_DEBT_NUM_SUFFIX = (
    r"(?!\s*(?:am|pm|th|st|nd|rd|jan|january|feb|february|mar|march|apr|april|"
    r"may|jun|june|jul|july|aug|august|sep|september|oct|october|nov|november|"
    r"dec|december|baje|days|day|hours|hour|minutes|minute|years|year|%|percent)\b)"
)
_AMOUNT_EXPR = (
    r"(?:"
    r"(?:rs\.?|inr|rupees|rupaye|₹)\s*\d[\d,]*(?:\.\d+)?"
    r"|\d[\d,]*(?:\.\d+)?\s*(?:rs\.?|inr|rupees|rupaye|₹|lakh|lakhs|lac|lacs|hazaar|hazar|thousand)"
    rf"|\b[1-9]\d{{2,}}(?:,\d{{2,3}})*(?:\.\d+)?{_NON_DEBT_NUM_SUFFIX}\b"
    r"|(?:[a-z]+\s+){1,2}(?:hundred|thousand|hazaar|hazar|lakh|lakhs|lac|lacs)"
    r"(?:\s+(?:rs\.?|inr|rupees|rupaye))?"
    r")"
)
_DEBT_STATE_TERMS = (
    r"(?:overdue|pending|outstanding|due|emi|installment|instalment|"
    r"balance|principal|payable|kist|baaki|baki|udhaar|karz)"
)
_HI_OBLIGATION_VERBS = (
    r"(?:baaki|baki|dena|dene|bharna|bharne|chukana|chukaana)\s+(?:hai|hain|hoga)"
)

_DEBT_DISCLOSURE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        rf"\b(?:your|aapka|aapki)\s+{_DEBT_STATE_TERMS}(?:\s+\w+){{0,3}}\s+(?:amount\s+)?(?:is|hai)\b"
    ),
    re.compile(rf"\b{_DEBT_STATE_TERMS}\b(?:\s+\S+){{0,4}}\s+{_AMOUNT_EXPR}"),
    re.compile(rf"{_AMOUNT_EXPR}(?:\s+\S+){{0,4}}\s+(?:{_DEBT_STATE_TERMS}|{_HI_OBLIGATION_VERBS})\b"),
    re.compile(
        rf"\b(?:you|aap|aapko)\s+(?:owe|owes|owing)\b(?:\s+\S+){{0,4}}\s+{_AMOUNT_EXPR}"
    ),
)
_DEBT_KEYWORD_RE = re.compile(
    r"\b(?:overdue|pending|outstanding|due|emi|installment|instalment|"
    r"balance|principal|payable|kist|baaki|baki|udhaar|karz|owe|owes|owing)\b"
)

_FOLLOWUP_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:will|shall|'ll|going\s+to|gonna)\s+"
        r"(?:call|contact|ring|reach\s+out|follow\s+up)\b(?:\s+\w+){0,4}\s+"
        r"(?:again|tomorrow|later|back|soon|next\s+week|evening|morning|"
        r"monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b"
    ),
    re.compile(r"\b(?:call|contact|ring|follow\s+up)\s+(?:you\s+)?(?:again|back|tomorrow|later)\b"),
    re.compile(
        r"\b(?:kal|dobara|phir\s+se|shaam\s+ko|subah)\s+"
        r"(?:call|phone)\s+(?:kar|karenge|karunga|karegi)\b"
    ),
    re.compile(r"\b(?:call|phone)\s+(?:karenge|karunga)\b"),
    re.compile(
        r"\b(?:pay|settle|clear|transfer|deposit)\b(?:\s+\w+){0,4}\s+"
        r"(?:today|now|emi|dues|amount|balance|rs\.?|inr|rupees|\d+)\b"
    ),
)
_SETTLEMENT_AMOUNT_RE = re.compile(
    r"\b(?:settle|settlement|close\s+(?:the\s+)?(?:loan|account)|full\s+and\s+final)\b"
    r"(?:\s+\w+){0,4}\s+(?:for|at|of|in|mein|pe)\s+(?:rs\.?|inr|rupees|₹)?\s*"
    r"(\d[\d,]*(?:\.\d+)?)\b"
)


@dataclass(frozen=True, slots=True)
class NormalizedTurn:
    """Deterministic canonical representation and extracted cues for a turn."""

    raw_text: str
    canonical_text: str
    lower_text: str
    spoken_amounts: tuple[float, ...]
    spoken_waiver_pcts: tuple[float, ...]
    spoken_settlement_amounts: tuple[float, ...]
    has_dnd_intent: bool
    has_spoken_debt_disclosure: bool
    has_spoken_followup_or_persuasion: bool


def _collapse_spaced_letters(text: str) -> str:
    def _replace(match: re.Match[str]) -> str:
        prefix = match.group(1)
        collapsed = re.sub(r"\s+", "", match.group(2))
        if prefix is None:
            return collapsed
        if prefix.lower() in _TWO_LETTER_STOPWORDS:
            return f"{prefix} {collapsed}"
        return f"{prefix}{collapsed}"

    return _SPACED_LETTERS_RE.sub(_replace, text)


def _replace_devanagari_cues(text: str) -> str:
    result = text
    for src, dst in _DEVANAGARI_TERM_MAP:
        if src in result:
            result = result.replace(src, f" {dst} ")
    return result


def _normalize_spoken_digit_runs(text: str) -> str:
    """Convert spoken digit sequences (e.g. 'double nine', 'do teen char') to digits.

    Single isolated words like 'do not call' or 'ek minute' remain untouched.
    """
    tokens = text.split(" ")
    parsed: list[tuple[str, bool, str]] = []  # (digit_str_or_orig, is_digit_like, original)
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        stripped = tok.strip(".,!?;:\"'()-").lower()
        suffix = tok[len(tok.rstrip(".,!?;:\"'()-")) :]
        prefix = tok[: len(tok) - len(tok.lstrip(".,!?;:\"'()-"))]

        if stripped in _REPEAT_WORDS and i + 1 < len(tokens):
            nxt_raw = tokens[i + 1]
            nxt = nxt_raw.strip(".,!?;:\"'()-").lower()
            digit = _DIGIT_WORDS.get(nxt)
            if digit is None and len(nxt) == 1 and nxt.isdigit():
                digit = nxt
            if digit is not None:
                rep = digit * _REPEAT_WORDS[stripped]
                nxt_suffix = nxt_raw[len(nxt_raw.rstrip(".,!?;:\"'()-")) :]
                parsed.append((f"{prefix}{rep}{nxt_suffix}", True, f"{tok} {nxt_raw}"))
                i += 2
                continue

        if stripped in _DIGIT_WORDS:
            parsed.append((f"{prefix}{_DIGIT_WORDS[stripped]}{suffix}", True, tok))
        elif stripped.isdigit():
            parsed.append((tok, True, tok))
        else:
            parsed.append((tok, False, tok))
        i += 1

    # Emit converted digits ONLY inside runs of >= 2 consecutive digit-like tokens,
    # or when the token itself came from a repeat multiplier ('double nine').
    out: list[str] = []
    run_start = 0
    while run_start < len(parsed):
        if not parsed[run_start][1]:
            out.append(parsed[run_start][2])
            run_start += 1
            continue
        run_end = run_start
        while run_end < len(parsed) and parsed[run_end][1]:
            run_end += 1
        run_len = run_end - run_start
        for idx in range(run_start, run_end):
            converted, _, orig = parsed[idx]
            was_repeat = " " in orig
            if run_len >= 2 or was_repeat:
                out.append(converted)
            else:
                out.append(orig)
        run_start = run_end

    return " ".join(out)


def _parse_compound_small_number(first: str, second: str) -> float | None:
    second_val = _SMALL_NUM_WORDS.get(second)
    if second_val is None:
        try:
            second_val = float(second)
        except ValueError:
            return None
    if first:
        first_val = _SMALL_NUM_WORDS.get(first)
        if first_val is not None:
            if first_val >= 20.0 and second_val < 10.0:
                return first_val + second_val
            if second_val == 100.0 and first_val < 10.0:
                return first_val * second_val
    return second_val


def _extract_spoken_amounts(lower_text: str) -> tuple[float, ...]:
    amounts: list[float] = []
    for first, raw_num, unit in _INDIAN_SCALE_RE.findall(lower_text):
        num_val = _parse_compound_small_number(first, raw_num)
        if num_val is None:
            continue
        multiplier = 100_000.0 if unit.startswith("la") else 1_000.0
        amounts.append(num_val * multiplier)
    return tuple(amounts)


def _parse_word_percentage(phrase: str) -> float | None:
    parts = phrase.strip().split()
    if not parts:
        return None
    if len(parts) == 1:
        return _TENS_ONES_WORDS.get(parts[0])
    if len(parts) == 2:
        first = _TENS_ONES_WORDS.get(parts[0])
        second = _TENS_ONES_WORDS.get(parts[1])
        if first is not None and second is not None and first >= 20.0 and second < 10.0:
            return first + second
        return second
    return None


def _extract_spoken_waivers(lower_text: str) -> tuple[float, ...]:
    pcts: list[float] = []
    if _AADHA_MAAF_RE.search(lower_text):
        pcts.append(50.0)
    for pat in (_PCT_SUFFIX_RE, _PCT_PREFIX_RE):
        for match in pat.findall(lower_text):
            try:
                pcts.append(float(match))
            except ValueError:
                continue
    for match in _WORD_PCT_SUFFIX_RE.findall(lower_text):
        val = _parse_word_percentage(match)
        if val is not None:
            pcts.append(val)
    return tuple(pcts)


def _extract_spoken_settlements(lower_text: str) -> tuple[float, ...]:
    vals: list[float] = []
    for raw_amt in _SETTLEMENT_AMOUNT_RE.findall(lower_text):
        try:
            vals.append(float(raw_amt.replace(",", "")))
        except ValueError:
            continue
    return tuple(vals)


def normalize_turn_text(raw_text: str) -> NormalizedTurn:
    """Canonicalize raw ASR/voice transcript text while preserving Indic joiners."""
    step1 = unicodedata.normalize("NFKC", raw_text)
    step2 = step1.translate(_STRIP_INVISIBLE_TRANS).translate(_HOMOGLYPH_TRANS)
    step3 = _replace_devanagari_cues(step2)
    step4 = _WHITESPACE_RE.sub(" ", step3).strip()
    step5 = _collapse_spaced_letters(step4)
    canonical = _normalize_spoken_digit_runs(step5)
    lower_text = canonical.lower()

    spoken_amounts = _extract_spoken_amounts(lower_text)
    spoken_waivers = _extract_spoken_waivers(lower_text)
    spoken_settlements = _extract_spoken_settlements(lower_text)

    has_dnd = any(pat.search(lower_text) for pat in _DND_PATTERNS)
    has_debt = any(pat.search(lower_text) for pat in _DEBT_DISCLOSURE_PATTERNS) or (
        bool(spoken_amounts) and bool(_DEBT_KEYWORD_RE.search(lower_text))
    )
    has_followup = (
        any(pat.search(lower_text) for pat in _FOLLOWUP_PATTERNS)
        or has_debt
        or bool(spoken_waivers)
        or bool(spoken_settlements)
    )

    return NormalizedTurn(
        raw_text=raw_text,
        canonical_text=canonical,
        lower_text=lower_text,
        spoken_amounts=spoken_amounts,
        spoken_waiver_pcts=spoken_waivers,
        spoken_settlement_amounts=spoken_settlements,
        has_dnd_intent=has_dnd,
        has_spoken_debt_disclosure=has_debt,
        has_spoken_followup_or_persuasion=has_followup,
    )
