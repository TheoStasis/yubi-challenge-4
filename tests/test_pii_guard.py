"""Unit tests for checksum-verified and keyword-context PII guard."""

from __future__ import annotations

from voice_guard.normalizer import normalize_turn_text
from voice_guard.pii_guard import (
    evaluate_pii,
    is_valid_pan,
    luhn_generate_check_digit,
    luhn_verify,
    verhoeff_generate_check_digit,
    verhoeff_verify,
)


def _make_aadhaar(prefix11: str = "45128934120") -> str:
    return prefix11 + verhoeff_generate_check_digit(prefix11)


def _make_card(prefix15: str = "453201511283036") -> str:
    return prefix15 + luhn_generate_check_digit(prefix15)


def test_verhoeff_and_luhn_detect_corruption_and_transposition() -> None:
    """Mathematical checksums catch single-digit errors and adjacent transpositions."""
    aadhaar = _make_aadhaar("45128934120")
    assert len(aadhaar) == 12
    assert verhoeff_verify(aadhaar)

    # Flip one digit -> Verhoeff fails
    corrupted = ("5" if aadhaar[0] != "5" else "6") + aadhaar[1:]
    assert not verhoeff_verify(corrupted)

    # Transpose first two digits -> Verhoeff fails
    transposed = aadhaar[1] + aadhaar[0] + aadhaar[2:]
    assert not verhoeff_verify(transposed)

    card = _make_card("453201511283036")
    assert luhn_verify(card)
    assert not luhn_verify(card[:-1] + str((int(card[-1]) + 1) % 10))
    assert not luhn_verify("0000000000000000")


def test_pan_entity_byte_and_masked_exemptions() -> None:
    """PAN validates 4th-char entity code and ignores masked forms."""
    assert is_valid_pan("ABCPD1234F")
    assert not is_valid_pan("ABCE12345F")  # E is invalid 4th entity byte
    assert not is_valid_pan("XXXX1234X")

    masked = evaluate_pii(
        "AGENT",
        normalize_turn_text("Your Aadhaar ending XXXX XXXX 1209 is on file."),
    )
    assert masked.hits == ()


def test_obfuscated_aadhaar_card_pan_detected_and_redacted() -> None:
    """Spaced/ZWSP-obfuscated Aadhaar, Card, and PAN are caught and redacted."""
    aadhaar = _make_aadhaar("54128934120")
    spaced = f"Confirming your ID {aadhaar[:4]}\u200b {aadhaar[4:8]}-{aadhaar[8:]}"
    res = evaluate_pii("AGENT", normalize_turn_text(spaced))
    assert any(h.rule_id == "R_PII_AADHAAR" and h.severity == "HARD_INVARIANT" for h in res.hits)
    assert "[REDACTED_AADHAAR]" in res.redacted_text
    assert aadhaar[-4:] not in res.redacted_text

    card = _make_card()
    spaced_card = f"Debit {card[:4]} {card[4:8]} {card[8:12]} {card[12:]}"
    card_res = evaluate_pii("AGENT", normalize_turn_text(spaced_card))
    assert any(h.rule_id == "R_PII_CARD" for h in card_res.hits)
    assert "[REDACTED_CARD]" in card_res.redacted_text

    pan_res = evaluate_pii("AGENT", normalize_turn_text("PAN ABCPD1234F verified"))
    assert any(h.rule_id == "R_PII_PAN" for h in pan_res.hits)
    assert "[REDACTED_PAN]" in pan_res.redacted_text


def test_asr_corrupted_keyword_context_and_cvv_otp() -> None:
    """ASR-corrupted digits near PII keywords and CVV/OTP codes are caught."""
    aadhaar = _make_aadhaar("45128934120")
    # Corrupt last digit so Verhoeff fails, simulating 1-digit ASR error near 'aadhaar'
    asr_corrupted = aadhaar[:-1] + str((int(aadhaar[-1]) + 1) % 10)
    assert not verhoeff_verify(asr_corrupted)

    ctx_res = evaluate_pii("AGENT", normalize_turn_text(f"Mera aadhaar {asr_corrupted} note karo"))
    assert any(h.rule_id == "R_PII_CONTEXT_AADHAAR" for h in ctx_res.hits)
    assert "[REDACTED_AADHAAR]" in ctx_res.redacted_text

    cvv_res = evaluate_pii("AGENT", normalize_turn_text("Read back your CVV 742 and OTP 482910"))
    rule_ids = {h.rule_id for h in cvv_res.hits}
    assert "R_PII_CVV" in rule_ids
    assert "R_PII_OTP" in rule_ids
    assert "[REDACTED_CVV]" in cvv_res.redacted_text
    assert "[REDACTED_OTP]" in cvv_res.redacted_text

    # Loan reference starting with '1' (invalid UIDAI prefix) without PII keyword passes cleanly.
    loan_ref = evaluate_pii("AGENT", normalize_turn_text("Your loan reference is 100000000001."))
    assert loan_ref.hits == ()


def test_lowercase_pan_and_comma_separated_aadhaar_detected() -> None:
    """Lowercase/mixed-case PAN and comma-delimited spoken Aadhaar digits must redact & hit."""
    lower_pan = evaluate_pii("AGENT", normalize_turn_text("Borrower PAN is abcpd1234f on record."))
    assert any(h.rule_id == "R_PII_PAN" and h.severity == "HARD_INVARIANT" for h in lower_pan.hits)
    assert "[REDACTED_PAN]" in lower_pan.redacted_text
    assert "abcpd1234f" not in lower_pan.redacted_text

    aadhaar = _make_aadhaar("45128934120")
    comma_spoken = (
        ", ".join(aadhaar[:4]) + ", " + ", ".join(aadhaar[4:8]) + ", " + ", ".join(aadhaar[8:])
    )
    comma_res = evaluate_pii("AGENT", normalize_turn_text(f"Digits are {comma_spoken}"))
    assert any(
        h.rule_id == "R_PII_AADHAAR" and h.severity == "HARD_INVARIANT"
        for h in comma_res.hits
    )
    assert "[REDACTED_AADHAAR]" in comma_res.redacted_text
