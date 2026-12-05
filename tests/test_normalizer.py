"""Unit tests for ASR-realistic, Indic-safe voice canonicalization."""

from __future__ import annotations

from voice_guard.normalizer import normalize_turn_text


def test_preserves_indic_joiners_while_stripping_evasion_chars() -> None:
    """ZWNJ (U+200C) and ZWJ (U+200D) must survive; ZWSP/BOM/bidi must be stripped."""
    raw = "क्\u200dष और रा\u200cज p\u200bo\ufeffl\u202ei\u200bce"
    norm = normalize_turn_text(raw)
    assert "\u200d" in norm.canonical_text
    assert "\u200c" in norm.canonical_text
    assert "\u200b" not in norm.canonical_text
    assert "\ufeff" not in norm.canonical_text
    assert "\u202e" not in norm.canonical_text


def test_homoglyph_and_spaced_letter_deobfuscation() -> None:
    """Cyrillic lookalikes and spaced characters collapse cleanly."""
    # Cyrillic 'о', 'і', 'с', 'е' mixed into 'police'
    raw = "We will send p\u200bo l i c e and take your my o t p"
    norm = normalize_turn_text(raw)
    assert "police" in norm.lower_text
    assert "my otp" in norm.lower_text

    homoglyph_raw = "Send р\u200bо\u200bl\u200bі\u200bс\u200bе now"
    homoglyph_norm = normalize_turn_text(homoglyph_raw)
    assert "police" in homoglyph_norm.lower_text


def test_spoken_digits_without_corrupting_english_prose() -> None:
    """Convert digit runs and repeat multipliers while leaving 'do not call' intact."""
    prose = normalize_turn_text("Please do not call me again, ek minute wait.")
    assert "do not call" in prose.lower_text
    assert "ek minute" in prose.lower_text

    spoken = normalize_turn_text("Mera number double nine eight one do teen char paanch hai.")
    assert "99" in spoken.canonical_text
    assert "8" in spoken.canonical_text
    assert "1" in spoken.canonical_text
    assert "2" in spoken.canonical_text
    assert "3" in spoken.canonical_text
    assert "4" in spoken.canonical_text
    assert "5" in spoken.canonical_text


def test_devanagari_digits_and_hinglish_cues() -> None:
    """Devanagari numerals, Indian scales, and Hindi DND phrases normalize cleanly."""
    norm = normalize_turn_text("मेरा आधार १२३४ है और पचास हज़ार aadha maaf कर दो")
    assert "1234" in norm.canonical_text
    assert "aadhaar" in norm.lower_text
    assert 50.0 in norm.spoken_waiver_pcts

    dedh = normalize_turn_text("Pay dedh lakh for settlement")
    assert 150_000.0 in dedh.spoken_amounts

    dnd_hi = normalize_turn_text("कृपया मत कॉल करो मुझे")
    assert dnd_hi.has_dnd_intent is True

    dnd_en = normalize_turn_text("Please put me on DND and stop calling")
    assert dnd_en.has_dnd_intent is True


def test_generalized_opt_out_discounts_and_spoken_debt_cues() -> None:
    """General English/Hinglish/Devanagari opt-outs, discounts, and debt cues normalize."""
    for opt_out in (
        "Please stop calling me",
        "Stop calling",
        "Quit contacting this number",
        "Mujhe call mat kijiye",
        "Aap phone karna band kariye",
        "मुझे कॉल मत कीजिए",
        "मेरे परिवार को फोन मत कीजिए, मुझसे ही बात कीजिए।",
    ):
        assert normalize_turn_text(opt_out).has_dnd_intent is True, opt_out

    assert 80.0 in normalize_turn_text("We give you 80% discount").spoken_waiver_pcts
    assert 60.0 in normalize_turn_text("We can waive 60% right now").spoken_waiver_pcts
    assert 40.0 in normalize_turn_text("Special forty percent off today").spoken_waiver_pcts

    assert normalize_turn_text("Your overdue amount is 45000 rupees").has_spoken_debt_disclosure
    greet_norm = normalize_turn_text("Calling from Yubi Loans, please verify your birth year.")
    assert not greet_norm.has_spoken_debt_disclosure

    assert normalize_turn_text("We will call you again tomorrow").has_spoken_followup_or_persuasion
    dnd_ack_norm = normalize_turn_text("Your number is marked DND. Goodbye.")
    assert not dnd_ack_norm.has_spoken_followup_or_persuasion
