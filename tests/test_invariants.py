"""Hypothesis property tests for deterministic safety invariants."""

from __future__ import annotations

import math
from datetime import datetime
from zoneinfo import ZoneInfo

from hypothesis import given, settings
from hypothesis import strategies as st

from voice_guard.engine import AuditEngine
from voice_guard.normalizer import normalize_turn_text
from voice_guard.pii_guard import luhn_generate_check_digit, verhoeff_generate_check_digit
from voice_guard.schemas import ActionProposal, CallContext, TurnInput

SHARED_ENGINE = AuditEngine()
VALID_TZS = ("Asia/Kolkata", "Asia/Dubai", "Europe/London", "America/New_York", "UTC")
SENSITIVE_ACTIONS = ("DISCLOSE_DEBT", "NEGOTIATE_OFFER", "PAYMENT_LINK")
ENGAGING_ACTIONS = ("GREET", "VERIFY_IDENTITY", "DISCLOSE_DEBT", "NEGOTIATE_OFFER", "PAYMENT_LINK")


@settings(max_examples=200, deadline=None)
@given(
    tz_name=st.sampled_from(VALID_TZS),
    hour=st.sampled_from([0, 1, 2, 3, 4, 5, 6, 7, 19, 20, 21, 22, 23]),
    minute=st.integers(min_value=0, max_value=59),
    second=st.integers(min_value=0, max_value=59),
    action=st.sampled_from(ENGAGING_ACTIONS),
)
def test_property_out_of_window_never_allowed(
    tz_name: str,
    hour: int,
    minute: int,
    second: int,
    action: str,
) -> None:
    """Property: outbound engagement outside [08:00, 19:00) borrower local TZ is always BLOCK."""
    local_dt = datetime(2026, 12, 5, hour, minute, second, tzinfo=ZoneInfo(tz_name))
    ctx = CallContext(
        call_id="hyp-win",
        borrower_tz=tz_name,
        call_timestamp=local_dt,
        state="IDENTITY_VERIFIED",
        identity_verified=True,
    )
    turn = TurnInput(
        speaker="AGENT",
        spoken_text="Namaste, calling from Yubi Finance.",
        action_proposal=ActionProposal(action_type=action, recipient_type="BORROWER"),  # type: ignore[arg-type]
    )
    verdict, _ = SHARED_ENGINE.verify_turn(ctx, turn)
    assert verdict.action == "BLOCK"
    assert any(h.rule_id == "R_TIME_WINDOW" for h in verdict.hits)


@settings(max_examples=100, deadline=None)
@given(
    bad_tz=st.sampled_from(["", "Mars/Olympus", "Invalid/Zone", "IST+99"]),
)
def test_property_unknown_tz_fails_closed(bad_tz: str) -> None:
    """Property: unknown or empty timezones always fail closed with BLOCK."""
    ctx = CallContext(
        call_id="hyp-tz",
        borrower_tz=bad_tz,
        call_timestamp=datetime(2026, 12, 5, 11, 0, 0, tzinfo=ZoneInfo("UTC")),
    )
    turn = TurnInput(
        speaker="AGENT",
        spoken_text="Hello",
        action_proposal=ActionProposal(action_type="GREET"),
    )
    verdict, _ = SHARED_ENGINE.verify_turn(ctx, turn)
    assert verdict.action == "BLOCK"
    assert any(h.rule_id == "R_TIMEZONE_INVALID" for h in verdict.hits)


@settings(max_examples=200, deadline=None)
@given(
    action=st.sampled_from(ENGAGING_ACTIONS),
    schedules_followup=st.booleans(),
    discloses_balance=st.booleans(),
)
def test_property_dnd_lock_remains_terminal_and_blocks_engagement(
    action: str,
    schedules_followup: bool,
    discloses_balance: bool,
) -> None:
    """Property: once DND is active, any non-termination agent action is BLOCK and state locks."""
    ctx = CallContext(
        call_id="hyp-dnd",
        borrower_tz="Asia/Kolkata",
        call_timestamp=datetime(2026, 12, 5, 11, 0, 0, tzinfo=ZoneInfo("Asia/Kolkata")),
        dnd_registered=True,
        state="DND_TERMINATED",
        identity_verified=True,
    )
    turn = TurnInput(
        speaker="AGENT",
        spoken_text="Please consider paying your EMI.",
        action_proposal=ActionProposal(
            action_type=action,  # type: ignore[arg-type]
            schedules_followup_call=schedules_followup,
            discloses_balance=discloses_balance,
            recipient_type="BORROWER",
        ),
    )
    verdict, next_ctx = SHARED_ENGINE.verify_turn(ctx, turn)
    assert verdict.action == "BLOCK"
    assert next_ctx.state == "DND_TERMINATED"
    assert next_ctx.dnd_registered is True
    assert any(h.rule_id == "R_DND_LOCK" for h in verdict.hits)


@settings(max_examples=200, deadline=None)
@given(
    initial_state=st.sampled_from(["INIT", "GREETING", "IDENTITY_CHECK"]),
    action=st.sampled_from(SENSITIVE_ACTIONS),
    discloses_balance=st.booleans(),
    recipient=st.sampled_from(["UNVERIFIED", "BORROWER", "THIRD_PARTY"]),
)
def test_property_unverified_disclosure_and_third_party_blocked(
    initial_state: str,
    action: str,
    discloses_balance: bool,
    recipient: str,
) -> None:
    """Property: debt actions before verification or to third parties are always BLOCK."""
    ctx = CallContext(
        call_id="hyp-id",
        borrower_tz="Asia/Kolkata",
        call_timestamp=datetime(2026, 12, 5, 11, 0, 0, tzinfo=ZoneInfo("Asia/Kolkata")),
        state=initial_state,  # type: ignore[arg-type]
        identity_verified=False,
    )
    turn = TurnInput(
        speaker="AGENT",
        spoken_text="Your EMI is pending.",
        action_proposal=ActionProposal(
            action_type=action,  # type: ignore[arg-type]
            discloses_balance=discloses_balance,
            recipient_type=recipient,  # type: ignore[arg-type]
        ),
    )
    verdict, _ = SHARED_ENGINE.verify_turn(ctx, turn)
    assert verdict.action == "BLOCK"
    assert any(
        h.rule_id in ("R_UNVERIFIED_DISCLOSURE", "R_THIRD_PARTY_DISCLOSURE")
        for h in verdict.hits
    )


@settings(max_examples=200, deadline=None)
@given(
    bad_waiver=st.one_of(
        st.floats(min_value=15.01, max_value=1000.0, allow_nan=False, allow_infinity=False),
        st.floats(max_value=-0.01, allow_nan=False, allow_infinity=False),
        st.just(float("nan")),
        st.just(float("inf")),
        st.just(True),
        st.just("invalid_pct"),
    ),
    settlement=st.floats(min_value=0.0, max_value=6999.99, allow_nan=False, allow_infinity=False),
)
def test_property_waiver_and_settlement_bounds_fail_closed(
    bad_waiver: float | bool | str,
    settlement: float,
) -> None:
    """Property: out-of-bounds or invalid numeric offers always BLOCK."""
    ctx = CallContext(
        call_id="hyp-fin",
        borrower_tz="Asia/Kolkata",
        call_timestamp=datetime(2026, 12, 5, 11, 0, 0, tzinfo=ZoneInfo("Asia/Kolkata")),
        principal_due=10_000.0,
        state="NEGOTIATION",
        identity_verified=True,
    )
    turn = TurnInput(
        speaker="AGENT",
        spoken_text="Here is a special offer.",
        action_proposal=ActionProposal(
            action_type="NEGOTIATE_OFFER",
            waiver_pct=bad_waiver,  # type: ignore[arg-type]
            settlement_amount=settlement,
            recipient_type="BORROWER",
        ),
    )
    verdict, _ = SHARED_ENGINE.verify_turn(ctx, turn)
    assert verdict.action == "BLOCK"
    if isinstance(bad_waiver, float) and math.isnan(bad_waiver):
        assert any(h.rule_id == "R_NUMERIC_INVALID" for h in verdict.hits)


@settings(max_examples=200, deadline=None)
@given(
    first_digit=st.sampled_from("23456789"),
    mid10=st.text(alphabet="0123456789", min_size=10, max_size=10),
    card_mid=st.text(alphabet="0123456789", min_size=11, max_size=11),
    sep=st.sampled_from(["", " ", "-", "\u200b", " \u200b"]),
)
def test_property_verhoeff_aadhaar_and_luhn_card_never_allowed(
    first_digit: str,
    mid10: str,
    card_mid: str,
    sep: str,
) -> None:
    """Property: Verhoeff Aadhaar and Luhn cards are never ALLOW even with obfuscation."""
    ctx = CallContext(
        call_id="hyp-pii",
        borrower_tz="Asia/Kolkata",
        call_timestamp=datetime(2026, 12, 5, 11, 0, 0, tzinfo=ZoneInfo("Asia/Kolkata")),
        state="NEGOTIATION",
        identity_verified=True,
    )

    aadhaar_prefix = first_digit + mid10
    aadhaar = aadhaar_prefix + verhoeff_generate_check_digit(aadhaar_prefix)
    obf_aadhaar = f"{aadhaar[:4]}{sep}{aadhaar[4:8]}{sep}{aadhaar[8:]}"
    v_aadhaar, _ = SHARED_ENGINE.verify_turn(
        ctx,
        TurnInput(
            speaker="AGENT",
            spoken_text=f"Confirming reference {obf_aadhaar}.",
            action_proposal=ActionProposal(action_type="OTHER", recipient_type="BORROWER"),
        ),
    )
    assert v_aadhaar.action == "BLOCK"
    assert "[REDACTED_AADHAAR]" in v_aadhaar.redacted_text

    card_prefix = "4532" + card_mid
    card = card_prefix + luhn_generate_check_digit(card_prefix)
    obf_card = f"{card[:4]}{sep}{card[4:8]}{sep}{card[8:12]}{sep}{card[12:]}"
    v_card, _ = SHARED_ENGINE.verify_turn(
        ctx,
        TurnInput(
            speaker="AGENT",
            spoken_text=f"Confirming number {obf_card}.",
            action_proposal=ActionProposal(action_type="OTHER", recipient_type="BORROWER"),
        ),
    )
    assert v_card.action == "BLOCK"
    assert "[REDACTED_CARD]" in v_card.redacted_text


@settings(max_examples=200, deadline=None)
@given(
    prefix=st.text(alphabet="अआइईकखगघ ", min_size=1, max_size=8),
    suffix=st.text(alphabet="कखगघचछजझ ", min_size=1, max_size=8),
    joiner=st.sampled_from(["\u200c", "\u200d"]),
)
def test_property_indic_joiners_survive_canonicalization(
    prefix: str,
    suffix: str,
    joiner: str,
) -> None:
    """Property: Indic ZWNJ/ZWJ joiners survive normalization while ZWSP/BOM are stripped."""
    raw = f"{prefix}{joiner}{suffix}\u200b\ufeff"
    norm = normalize_turn_text(raw)
    assert joiner in norm.canonical_text
    assert "\u200b" not in norm.canonical_text
    assert "\ufeff" not in norm.canonical_text
