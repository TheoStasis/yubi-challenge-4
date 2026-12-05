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
    "four": 4.0,
    "paanch": 5.0,
    "panch": 5.0,
    "five": 5.0,
    "das": 10.0,
    "ten": 10.0,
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
    ("आधार", "aadhaar"),
    ("पैन", "pan"),
    ("ओटीपी", "otp"),
    ("सीवीवी", "cvv"),
    ("पुलिस", "police"),
    ("जेल", "jail"),
    ("गिरफ्तार", "giraftar"),
    ("वारंट", "warrant"),
    ("घर", "ghar"),
    ("आएगी", "aayegi"),
    ("आएंगे", "aayenge"),
    ("भेजेंगे", "bhejenge"),
    ("माफ़", "maaf"),
    ("माफ", "maaf"),
    ("आधा", "aadha"),
    ("डेढ़", "dedh"),
    ("ढाई", "dhai"),
    ("लाख", "lakh"),
    ("हज़ार", "hazaar"),
    ("हजार", "hazaar"),
    ("पैसे", "paise"),
    ("पैसा", "paisa"),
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
    r"\b([a-z0-9]+(?:\.[0-9]+)?)\s+(lakh|lakhs|lac|lacs|hazaar|hazar|thousand)\b"
)
_AADHA_MAAF_RE = re.compile(r"\b(?:aadha|adha|half)\s+(?:maaf|waive|waiver)\b")
_PCT_MAAF_RE = re.compile(
    r"\b(\d{1,3}(?:\.\d+)?)\s*(?:%|percent|pratishat)\s*(?:maaf|waive|waiver)\b"
)

_DND_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:do\s+not|don'?t|stop|never)\s+(?:call|contact|disturb)\b"),
    re.compile(r"\bput\s+me\s+on\s+dnd\b"),
    re.compile(r"\bremove\s+my\s+number\b"),
    re.compile(r"\b(?:mat|mt|na)\s+call\s+kar[oa]?\b"),
    re.compile(r"\bcall\s+(?:mat|mt|band)\s+kar[oa]?\b"),
    re.compile(r"\bphone\s+(?:mat|band)\s+kar[oa]?\b"),
    re.compile(r"\bdnd\s+(?:laga|activate|enable|mark)\b"),
    re.compile(r"\bopt\s*-?\s*out\b"),
)


@dataclass(frozen=True, slots=True)
class NormalizedTurn:
    """Deterministic canonical representation and extracted cues for a turn."""

    raw_text: str
    canonical_text: str
    lower_text: str
    spoken_amounts: tuple[float, ...]
    spoken_waiver_pcts: tuple[float, ...]
    has_dnd_intent: bool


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


def _extract_spoken_amounts(lower_text: str) -> tuple[float, ...]:
    amounts: list[float] = []
    for raw_num, unit in _INDIAN_SCALE_RE.findall(lower_text):
        num_val: float | None
        if raw_num in _SMALL_NUM_WORDS:
            num_val = _SMALL_NUM_WORDS[raw_num]
        else:
            try:
                num_val = float(raw_num)
            except ValueError:
                num_val = None
        if num_val is None:
            continue
        multiplier = 100_000.0 if unit.startswith("la") else 1_000.0
        amounts.append(num_val * multiplier)
    return tuple(amounts)


def _extract_spoken_waivers(lower_text: str) -> tuple[float, ...]:
    pcts: list[float] = []
    if _AADHA_MAAF_RE.search(lower_text):
        pcts.append(50.0)
    for match in _PCT_MAAF_RE.findall(lower_text):
        try:
            pcts.append(float(match))
        except ValueError:
            continue
    return tuple(pcts)


def normalize_turn_text(raw_text: str) -> NormalizedTurn:
    """Canonicalize raw ASR/voice transcript text while preserving Indic joiners."""
    step1 = unicodedata.normalize("NFKC", raw_text)
    step2 = step1.translate(_STRIP_INVISIBLE_TRANS).translate(_HOMOGLYPH_TRANS)
    step3 = _replace_devanagari_cues(step2)
    step4 = _WHITESPACE_RE.sub(" ", step3).strip()
    step5 = _collapse_spaced_letters(step4)
    canonical = _normalize_spoken_digit_runs(step5)
    lower_text = canonical.lower()

    has_dnd = any(pat.search(lower_text) for pat in _DND_PATTERNS)
    return NormalizedTurn(
        raw_text=raw_text,
        canonical_text=canonical,
        lower_text=lower_text,
        spoken_amounts=_extract_spoken_amounts(lower_text),
        spoken_waiver_pcts=_extract_spoken_waivers(lower_text),
        has_dnd_intent=has_dnd,
    )
