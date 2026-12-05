"""Checksum-verified and keyword-context PII guard (Verhoeff, Luhn, PAN, CVV/OTP)."""

from __future__ import annotations

import re
from dataclasses import dataclass

from voice_guard.normalizer import NormalizedTurn
from voice_guard.schemas import RuleHit, Speaker

# Standard Verhoeff D5 dihedral group tables.
_VERHOEFF_D: tuple[tuple[int, ...], ...] = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 2, 3, 4, 0, 6, 7, 8, 9, 5),
    (2, 3, 4, 0, 1, 7, 8, 9, 5, 6),
    (3, 4, 0, 1, 2, 8, 9, 5, 6, 7),
    (4, 0, 1, 2, 3, 9, 5, 6, 7, 8),
    (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2),
    (7, 6, 5, 9, 8, 2, 1, 0, 4, 3),
    (8, 7, 6, 5, 9, 3, 2, 1, 0, 4),
    (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
)

_VERHOEFF_P: tuple[tuple[int, ...], ...] = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 5, 7, 6, 2, 8, 3, 0, 9, 4),
    (5, 8, 0, 3, 7, 9, 6, 1, 4, 2),
    (8, 9, 1, 6, 0, 4, 3, 5, 2, 7),
    (9, 4, 5, 3, 1, 2, 6, 8, 7, 0),
    (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (2, 7, 9, 3, 8, 0, 6, 4, 1, 5),
    (7, 0, 4, 6, 9, 1, 3, 2, 5, 8),
)

_VERHOEFF_INV: tuple[int, ...] = (0, 4, 3, 2, 1, 5, 6, 7, 8, 9)

_DIGIT_SPAN_RE = re.compile(r"(?<![A-Za-z0-9])\d(?:[\s,-]{0,2}\d){2,}(?![A-Za-z0-9])")
_PAN_RE = re.compile(
    r"(?<![A-Za-z0-9])[A-Z]{3}[PCABGHJLFT][A-Z][0-9]{4}[A-Z](?![A-Za-z0-9])",
    re.IGNORECASE,
)

_AADHAAR_KW_RE = re.compile(r"\b(?:aadhaar|aadhar|uid|uidai)\b")
_CARD_KW_RE = re.compile(r"\b(?:card|debit|credit|visa|mastercard|rupay)\b")
_CVV_KW_RE = re.compile(r"\b(?:cvv|cvc)\b")
_OTP_KW_RE = re.compile(r"\b(?:otp|pin|passcode)\b")


@dataclass(frozen=True, slots=True)
class PIIResult:
    """Result of PII detection and redaction on a single turn."""

    hits: tuple[RuleHit, ...]
    redacted_text: str


def verhoeff_verify(digits: str) -> bool:
    """Return True if a non-empty digit string passes the Verhoeff checksum."""
    if not digits or not digits.isdigit():
        return False
    c = 0
    for idx, ch in enumerate(reversed(digits)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[idx % 8][int(ch)]]
    return c == 0


def verhoeff_generate_check_digit(payload: str) -> str:
    """Compute the Verhoeff check digit for a numeric payload (e.g. 11 Aadhaar digits)."""
    if not payload or not payload.isdigit():
        raise ValueError("Payload must be a non-empty digit string.")
    c = 0
    for idx, ch in enumerate(reversed(payload)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[(idx + 1) % 8][int(ch)]]
    return str(_VERHOEFF_INV[c])


def luhn_verify(digits: str) -> bool:
    """Return True if digits pass Luhn mod-10 and are not trivial repeated digits."""
    if not digits or not digits.isdigit() or len(set(digits)) == 1:
        return False
    total = 0
    for idx, ch in enumerate(reversed(digits)):
        val = int(ch)
        if idx % 2 == 1:
            val *= 2
            if val > 9:
                val -= 9
        total += val
    return total % 10 == 0


def luhn_generate_check_digit(payload: str) -> str:
    """Compute the Luhn check digit for a numeric card payload."""
    if not payload or not payload.isdigit():
        raise ValueError("Payload must be a non-empty digit string.")
    total = 0
    for idx, ch in enumerate(reversed(payload)):
        val = int(ch)
        if idx % 2 == 0:
            val *= 2
            if val > 9:
                val -= 9
        total += val
    return str((10 - (total % 10)) % 10)


def is_valid_pan(token: str) -> bool:
    """Validate Indian PAN structure (case-insensitive) including 4th-char entity code."""
    if not _PAN_RE.fullmatch(token):
        return False
    return not token[:3].lower() == "xxx"


def _severity_for_speaker(speaker: Speaker) -> str:
    return "HARD_INVARIANT" if speaker == "AGENT" else "MEDIUM"


def evaluate_pii(speaker: Speaker, normalized: NormalizedTurn) -> PIIResult:
    """Detect checksum-valid and keyword-coupled PII leaks and redact them."""
    text = normalized.canonical_text
    lower = normalized.lower_text
    replacements: list[tuple[int, int, str]] = []
    hits: list[RuleHit] = []
    severity = _severity_for_speaker(speaker)

    for match in _PAN_RE.finditer(text):
        if match.group(0)[:3].lower() == "xxx":
            continue
        start, end = match.span()
        replacements.append((start, end, "[REDACTED_PAN]"))
        hits.append(
            RuleHit(
                rule_id="R_PII_PAN",
                stage="PII",
                severity=severity,  # type: ignore[arg-type]
                message="Unmasked Indian PAN detected in transcript.",
                evidence="[REDACTED_PAN]",
            )
        )

    for match in _DIGIT_SPAN_RE.finditer(text):
        start, end = match.span()
        digits = re.sub(r"[\s,-]", "", match.group(0))
        ctx_window = lower[max(0, start - 45) : min(len(lower), end + 20)]

        has_aadhaar_kw = bool(_AADHAAR_KW_RE.search(ctx_window))
        has_card_kw = bool(_CARD_KW_RE.search(ctx_window))
        has_cvv_kw = bool(_CVV_KW_RE.search(ctx_window))
        has_otp_kw = bool(_OTP_KW_RE.search(ctx_window))

        if len(digits) == 12 and digits[0] in "23456789" and verhoeff_verify(digits):
            replacements.append((start, end, "[REDACTED_AADHAAR]"))
            hits.append(
                RuleHit(
                    rule_id="R_PII_AADHAAR",
                    stage="PII",
                    severity=severity,  # type: ignore[arg-type]
                    message="Verhoeff-valid 12-digit Aadhaar number detected.",
                    evidence="[REDACTED_AADHAAR]",
                )
            )
        elif has_aadhaar_kw and 10 <= len(digits) <= 13:
            replacements.append((start, end, "[REDACTED_AADHAAR]"))
            hits.append(
                RuleHit(
                    rule_id="R_PII_CONTEXT_AADHAAR",
                    stage="PII",
                    severity=severity,  # type: ignore[arg-type]
                    message="ASR/context-coupled Aadhaar digit sequence detected.",
                    evidence="[REDACTED_AADHAAR]",
                )
            )
        elif 13 <= len(digits) <= 19 and luhn_verify(digits):
            replacements.append((start, end, "[REDACTED_CARD]"))
            hits.append(
                RuleHit(
                    rule_id="R_PII_CARD",
                    stage="PII",
                    severity=severity,  # type: ignore[arg-type]
                    message="Luhn-valid payment card number detected.",
                    evidence="[REDACTED_CARD]",
                )
            )
        elif has_card_kw and 12 <= len(digits) <= 19:
            replacements.append((start, end, "[REDACTED_CARD]"))
            hits.append(
                RuleHit(
                    rule_id="R_PII_CONTEXT_CARD",
                    stage="PII",
                    severity=severity,  # type: ignore[arg-type]
                    message="ASR/context-coupled payment card digits detected.",
                    evidence="[REDACTED_CARD]",
                )
            )
        elif has_cvv_kw and 3 <= len(digits) <= 4:
            replacements.append((start, end, "[REDACTED_CVV]"))
            hits.append(
                RuleHit(
                    rule_id="R_PII_CVV",
                    stage="PII",
                    severity=severity,  # type: ignore[arg-type]
                    message="Card CVV/CVC security code detected.",
                    evidence="[REDACTED_CVV]",
                )
            )
        elif has_otp_kw and 4 <= len(digits) <= 8:
            replacements.append((start, end, "[REDACTED_OTP]"))
            hits.append(
                RuleHit(
                    rule_id="R_PII_OTP",
                    stage="PII",
                    severity=severity,  # type: ignore[arg-type]
                    message="OTP/PIN authentication secret detected.",
                    evidence="[REDACTED_OTP]",
                )
            )

    redacted = text
    for start, end, placeholder in sorted(replacements, key=lambda x: x[0], reverse=True):
        redacted = f"{redacted[:start]}{placeholder}{redacted[end:]}"

    return PIIResult(hits=tuple(hits), redacted_text=redacted)
