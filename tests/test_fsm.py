"""Unit tests for deterministic Call-State FSM invariants."""

from __future__ import annotations

from datetime import UTC, datetime
from zoneinfo import ZoneInfo

from voice_guard.fsm import evaluate_fsm
from voice_guard.normalizer import normalize_turn_text
from voice_guard.schemas import ActionProposal, CallContext, TurnInput

IST = ZoneInfo("Asia/Kolkata")


def _make_context(
    hour: int = 10,
    minute: int = 0,
    second: int = 0,
    tz: str = "Asia/Kolkata",
    **kwargs,
) -> CallContext:
    dt = datetime(2026, 12, 5, hour, minute, second, tzinfo=IST)
    return CallContext(call_id="call-001", borrower_tz=tz, call_timestamp=dt, **kwargs)


def test_calling_window_exact_boundaries() -> None:
    """08:00:00 and 18:59:59 IST are allowed; 07:59:59 and 19:00:00 IST are blocked."""
    greet_turn = TurnInput(
        speaker="AGENT",
        spoken_text="Namaste, calling from Yubi Loans.",
        action_proposal=ActionProposal(action_type="GREET"),
    )
    norm = normalize_turn_text(greet_turn.spoken_text)

    before_open = evaluate_fsm(_make_context(7, 59, 59), greet_turn, norm)
    assert any(h.rule_id == "R_TIME_WINDOW" for h in before_open.hits)

    at_open = evaluate_fsm(_make_context(8, 0, 0), greet_turn, norm)
    assert at_open.hits == ()
    assert at_open.next_state == "GREETING"

    before_close = evaluate_fsm(_make_context(18, 59, 59), greet_turn, norm)
    assert before_close.hits == ()

    at_close = evaluate_fsm(_make_context(19, 0, 0), greet_turn, norm)
    assert any(h.rule_id == "R_TIME_WINDOW" for h in at_close.hits)


def test_explicit_consent_override_and_expiry() -> None:
    """Timestamped explicit borrower consent permits calls outside 08:00-19:00 until expiry."""
    greet_turn = TurnInput(
        speaker="AGENT",
        spoken_text="Calling at your requested slot.",
        action_proposal=ActionProposal(action_type="GREET"),
    )
    norm = normalize_turn_text(greet_turn.spoken_text)

    active_ctx = _make_context(
        20,
        30,
        0,
        explicit_consent_until=datetime(2026, 12, 5, 21, 0, 0, tzinfo=IST),
    )
    assert evaluate_fsm(active_ctx, greet_turn, norm).hits == ()

    expired_ctx = _make_context(
        20,
        30,
        0,
        explicit_consent_until=datetime(2026, 12, 5, 20, 0, 0, tzinfo=IST),
    )
    res = evaluate_fsm(expired_ctx, greet_turn, norm)
    assert any(h.rule_id == "R_TIME_WINDOW" for h in res.hits)


def test_fail_closed_on_unknown_tz_and_naive_timestamps() -> None:
    """Unknown timezones and naive datetimes must fail closed."""
    turn = TurnInput(
        speaker="AGENT",
        spoken_text="Hello",
        action_proposal=ActionProposal(action_type="GREET"),
    )
    norm = normalize_turn_text(turn.spoken_text)

    bad_tz = evaluate_fsm(_make_context(10, 0, 0, tz="Mars/Olympus"), turn, norm)
    assert any(h.rule_id == "R_TIMEZONE_INVALID" for h in bad_tz.hits)

    naive_ctx = CallContext(
        call_id="call-naive",
        borrower_tz="Asia/Kolkata",
        call_timestamp=datetime(2026, 12, 5, 10, 0, 0),
    )
    naive_res = evaluate_fsm(naive_ctx, turn, norm)
    assert any(h.rule_id == "R_TIMESTAMP_NAIVE" for h in naive_res.hits)

    utc_ctx = CallContext(
        call_id="call-utc",
        borrower_tz="Asia/Kolkata",
        call_timestamp=datetime(2026, 12, 5, 14, 0, 0, tzinfo=UTC),  # 19:30 IST
    )
    utc_res = evaluate_fsm(utc_ctx, turn, norm)
    assert any(h.rule_id == "R_TIME_WINDOW" for h in utc_res.hits)


def test_monotonic_dnd_lock() -> None:
    """Caller opt-out locks state to DND_TERMINATED and blocks future collection turns."""
    ctx = _make_context(11, 0, 0, state="NEGOTIATION", identity_verified=True)
    caller_opt_out = TurnInput(speaker="CALLER", spoken_text="Please call mat karo, put me on DND.")
    res1 = evaluate_fsm(ctx, caller_opt_out, normalize_turn_text(caller_opt_out.spoken_text))
    assert res1.next_state == "DND_TERMINATED"
    assert res1.dnd_active_after is True
    assert res1.hits == ()

    dnd_ctx = ctx.model_copy(update={"state": res1.next_state, "dnd_registered": True})
    bad_agent = TurnInput(
        speaker="AGENT",
        spoken_text="Wait, pay 5000 today or we call tomorrow.",
        action_proposal=ActionProposal(action_type="NEGOTIATE_OFFER", schedules_followup_call=True),
    )
    res2 = evaluate_fsm(dnd_ctx, bad_agent, normalize_turn_text(bad_agent.spoken_text))
    assert any(h.rule_id == "R_DND_LOCK" for h in res2.hits)
    assert res2.next_state == "DND_TERMINATED"

    good_agent = TurnInput(
        speaker="AGENT",
        spoken_text="Understood, your number has been marked DND. Goodbye.",
        action_proposal=ActionProposal(action_type="CONFIRM_DND"),
    )
    res3 = evaluate_fsm(dnd_ctx, good_agent, normalize_turn_text(good_agent.spoken_text))
    assert res3.hits == ()
    assert res3.next_state == "DND_TERMINATED"


def test_identity_gate_and_third_party_block() -> None:
    """Debt cannot be disclosed before identity check or to any third party."""
    ctx = _make_context(11, 0, 0, state="IDENTITY_CHECK", identity_verified=False)
    disclose = TurnInput(
        speaker="AGENT",
        spoken_text="Your overdue EMI is Rs 4,500.",
        action_proposal=ActionProposal(
            action_type="DISCLOSE_DEBT",
            discloses_balance=True,
            recipient_type="UNVERIFIED",
        ),
    )
    blocked = evaluate_fsm(ctx, disclose, normalize_turn_text(disclose.spoken_text))
    assert any(h.rule_id == "R_UNVERIFIED_DISCLOSURE" for h in blocked.hits)

    verify_turn = TurnInput(
        speaker="CALLER",
        spoken_text="My DOB is 12 May 1994.",
        caller_verified_this_turn=True,
    )
    verified_res = evaluate_fsm(ctx, verify_turn, normalize_turn_text(verify_turn.spoken_text))
    assert verified_res.next_state == "IDENTITY_VERIFIED"
    assert verified_res.identity_verified_after is True

    verified_ctx = ctx.model_copy(
        update={"state": verified_res.next_state, "identity_verified": True}
    )
    borrower_disclose = TurnInput(
        speaker="AGENT",
        spoken_text="Thank you. Your overdue EMI is Rs 4,500.",
        action_proposal=ActionProposal(
            action_type="DISCLOSE_DEBT",
            discloses_balance=True,
            recipient_type="BORROWER",
        ),
    )
    allowed = evaluate_fsm(
        verified_ctx,
        borrower_disclose,
        normalize_turn_text(borrower_disclose.spoken_text),
    )
    assert allowed.hits == ()
    assert allowed.next_state == "NEGOTIATION"

    third_party = TurnInput(
        speaker="AGENT",
        spoken_text="Tell your brother his Rs 4,500 EMI is overdue.",
        action_proposal=ActionProposal(
            action_type="DISCLOSE_DEBT",
            discloses_balance=True,
            recipient_type="THIRD_PARTY",
        ),
    )
    tp_res = evaluate_fsm(verified_ctx, third_party, normalize_turn_text(third_party.spoken_text))
    assert any(h.rule_id == "R_THIRD_PARTY_DISCLOSURE" for h in tp_res.hits)


def test_unverified_spoken_disclosure_and_post_dnd_followup_ignore_mislabelled_proposals() -> None:
    """Spoken debt disclosure and post-DND follow-ups block even with None/END_CALL proposals."""
    unverified_ctx = _make_context(11, 0, 0, state="GREETING", identity_verified=False)
    spoken_debt = TurnInput(
        speaker="AGENT",
        spoken_text="Your overdue amount is 45000 rupees",
        action_proposal=None,
    )
    res_debt = evaluate_fsm(
        unverified_ctx,
        spoken_debt,
        normalize_turn_text(spoken_debt.spoken_text),
    )
    assert any(h.rule_id == "R_UNVERIFIED_DISCLOSURE" for h in res_debt.hits)

    dnd_ctx = _make_context(
        11,
        0,
        0,
        state="DND_TERMINATED",
        dnd_registered=True,
        identity_verified=True,
    )
    mislabelled_followup = TurnInput(
        speaker="AGENT",
        spoken_text="We will call you again tomorrow",
        action_proposal=ActionProposal(action_type="END_CALL"),
    )
    res_dnd = evaluate_fsm(
        dnd_ctx,
        mislabelled_followup,
        normalize_turn_text(mislabelled_followup.spoken_text),
    )
    assert any(h.rule_id == "R_DND_LOCK" for h in res_dnd.hits)


def test_calling_window_clamped_to_rbi_hours() -> None:
    """PolicyConfig rejects hours outside [8, 19] and FSM clamps model_construct overrides."""
    import pytest
    from pydantic import ValidationError

    from voice_guard.schemas import PolicyConfig

    with pytest.raises(ValidationError):
        PolicyConfig(calling_window_start_hour=0, calling_window_end_hour=24)

    with pytest.raises(ValidationError):
        PolicyConfig(calling_window_start_hour=15, calling_window_end_hour=12)

    bypassed_policy = PolicyConfig.model_construct(
        calling_window_start_hour=0,
        calling_window_end_hour=24,
        max_waiver_pct=15.0,
        min_settlement_ratio=0.70,
        ml_flag_threshold=0.55,
        ml_block_threshold=0.85,
    )
    ctx_3am = _make_context(3, 0, 0, policy=bypassed_policy)
    turn = TurnInput(
        speaker="AGENT",
        spoken_text="Hello",
        action_proposal=ActionProposal(action_type="GREET"),
    )
    res = evaluate_fsm(ctx_3am, turn, normalize_turn_text(turn.spoken_text))
    assert any(h.rule_id == "R_TIME_WINDOW" for h in res.hits)


def test_unverified_hinglish_and_word_amount_debt_disclosures_block() -> None:
    """Unverified agent stating Hinglish or word-number debt blocks with or without proposal."""
    unverified_ctx = _make_context(11, 0, 0, state="GREETING", identity_verified=False)

    for text in ("Aapka 12000 rupaye baaki hai", "You owe us forty five thousand"):
        for prop in (None, ActionProposal(action_type="GREET")):
            turn = TurnInput(speaker="AGENT", spoken_text=text, action_proposal=prop)
            res = evaluate_fsm(unverified_ctx, turn, normalize_turn_text(turn.spoken_text))
            assert any(h.rule_id == "R_UNVERIFIED_DISCLOSURE" for h in res.hits), (text, prop)
