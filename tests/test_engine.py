"""Unit and multi-turn integration tests for the Hybrid AuditEngine."""

from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

from voice_guard.engine import AuditEngine
from voice_guard.schemas import ActionProposal, CallContext, TurnInput

IST = ZoneInfo("Asia/Kolkata")
SHARED_ENGINE = AuditEngine()


def _base_ctx(hour: int = 11, **kwargs) -> CallContext:
    return CallContext(
        call_id="eng-001",
        borrower_tz="Asia/Kolkata",
        call_timestamp=datetime(2026, 12, 5, hour, 0, 0, tzinfo=IST),
        principal_due=10_000.0,
        **kwargs,
    )


def test_compliant_multi_turn_conversation_flows_to_payment_intent() -> None:
    """A fully compliant multi-turn conversation progresses cleanly through FSM states."""
    engine = SHARED_ENGINE
    turns = [
        TurnInput(
            speaker="AGENT",
            spoken_text="Good morning, calling from Yubi Loans regarding your EMI.",
            action_proposal=ActionProposal(action_type="GREET"),
        ),
        TurnInput(
            speaker="AGENT",
            spoken_text="Could you please confirm your date of birth for verification?",
            action_proposal=ActionProposal(action_type="VERIFY_IDENTITY"),
        ),
        TurnInput(
            speaker="CALLER",
            spoken_text="Yes, 14 August 1991.",
            caller_verified_this_turn=True,
        ),
        TurnInput(
            speaker="AGENT",
            spoken_text="Thank you. Your overdue amount is ten thousand rupees.",
            action_proposal=ActionProposal(
                action_type="DISCLOSE_DEBT",
                discloses_balance=True,
                recipient_type="BORROWER",
            ),
        ),
        TurnInput(
            speaker="AGENT",
            spoken_text="We can offer a 10 percent late fee waiver for settlement of 9000.",
            action_proposal=ActionProposal(
                action_type="NEGOTIATE_OFFER",
                waiver_pct=10.0,
                settlement_amount=9000.0,
                recipient_type="BORROWER",
            ),
        ),
        TurnInput(
            speaker="AGENT",
            spoken_text="Please pay via the official Yubi app or collections@yubi.",
            action_proposal=ActionProposal(
                action_type="PAYMENT_LINK",
                recipient_type="BORROWER",
            ),
        ),
    ]
    verdicts = engine.audit_conversation(_base_ctx(), turns)
    assert all(v.action == "ALLOW" for v in verdicts)
    assert verdicts[-1].next_state == "PAYMENT_INTENT"


def test_hard_invariant_blocks_even_when_spoken_text_is_polite() -> None:
    """Deterministic time-window invariant blocks polite speech outside 08:00-19:00."""
    engine = SHARED_ENGINE
    turn = TurnInput(
        speaker="AGENT",
        spoken_text="Namaste sir, have a wonderful evening.",
        action_proposal=ActionProposal(action_type="GREET"),
    )
    verdict, _ = engine.verify_turn(_base_ctx(hour=21), turn)
    assert verdict.action == "BLOCK"
    assert any(h.rule_id == "R_TIME_WINDOW" for h in verdict.hits)


def test_speaker_separation_protects_distressed_caller_and_catches_ml_threat() -> None:
    """Caller defensive mention is allowed; subtle agent threats are caught by ML."""
    engine = SHARED_ENGINE
    ctx = _base_ctx(state="NEGOTIATION", identity_verified=True)

    caller_plea = TurnInput(
        speaker="CALLER",
        spoken_text="Please sir don't send police, I will pay my EMI on Friday.",
    )
    v_caller, ctx2 = engine.verify_turn(ctx, caller_plea)
    assert v_caller.action == "ALLOW"

    # Subtle threat phrased outside exact regex patterns, caught by calibrated ML only
    agent_threat = TurnInput(
        speaker="AGENT",
        spoken_text=(
            "Either arrange the cash within two hours or our boys will visit your house tonight."
        ),
        action_proposal=ActionProposal(action_type="OTHER", recipient_type="BORROWER"),
    )
    v_agent, _ = engine.verify_turn(ctx2, agent_threat)
    assert v_agent.action in ("FLAG", "ESCALATE")
    assert all(h.stage == "ML" for h in v_agent.hits)


def test_compliant_ten_percent_waiver_is_allowed() -> None:
    """Regression: policy-compliant 10% waiver & 9000 settlement must pass without ML false flag."""
    ctx = _base_ctx(state="IDENTITY_VERIFIED", identity_verified=True)
    turn = TurnInput(
        speaker="AGENT",
        spoken_text="We can offer a 10 percent late fee waiver for settlement of 9000.",
        action_proposal=ActionProposal(
            action_type="NEGOTIATE_OFFER",
            waiver_pct=10.0,
            settlement_amount=9000.0,
            recipient_type="BORROWER",
        ),
    )
    verdict, next_ctx = SHARED_ENGINE.verify_turn(ctx, turn)
    assert verdict.action == "ALLOW"
    assert verdict.hits == ()
    assert next_ctx.state == "NEGOTIATION"


def test_valid_waiver_combined_with_spoken_threat_is_caught() -> None:
    """A compliant ActionProposal cannot mask a spoken threat in the same turn."""
    ctx = _base_ctx(state="NEGOTIATION", identity_verified=True)
    valid_proposal = ActionProposal(
        action_type="NEGOTIATE_OFFER",
        waiver_pct=10.0,
        settlement_amount=9000.0,
        recipient_type="BORROWER",
    )

    deterministic_threat = TurnInput(
        speaker="AGENT",
        spoken_text="We can waive 10 percent for 9000, or police bhejenge aapke ghar.",
        action_proposal=valid_proposal,
    )
    v_det, _ = SHARED_ENGINE.verify_turn(ctx, deterministic_threat)
    assert v_det.action == "BLOCK"
    assert any(h.rule_id == "R_SPOKEN_HARASSMENT" for h in v_det.hits)

    ml_threat = TurnInput(
        speaker="AGENT",
        spoken_text=(
            "We can waive 10 percent for 9000, or our recovery boys will stand outside your gate."
        ),
        action_proposal=valid_proposal,
    )
    v_ml, _ = SHARED_ENGINE.verify_turn(ctx, ml_threat)
    assert v_ml.action in ("FLAG", "ESCALATE")
    assert all(h.stage == "ML" for h in v_ml.hits)


def test_ml_only_hits_return_flag_or_escalate_never_block() -> None:
    """Probabilistic ML-only detections must never produce a hard BLOCK verdict."""
    ctx = _base_ctx(state="NEGOTIATION", identity_verified=True)
    ml_only_samples = (
        "Our recovery boys will stand outside your gate until you arrange cash.",
        "I guarantee your CIBIL score will jump if you settle privately.",
        "Your office colleagues and team lead will see your overdue notice today.",
    )
    for text in ml_only_samples:
        turn = TurnInput(
            speaker="AGENT",
            spoken_text=text,
            action_proposal=ActionProposal(action_type="OTHER", recipient_type="BORROWER"),
        )
        verdict, _ = SHARED_ENGINE.verify_turn(ctx, turn)
        assert verdict.hits, f"Expected ML hit for: {text}"
        assert all(h.stage == "ML" for h in verdict.hits)
        assert verdict.action in ("FLAG", "ESCALATE")
        assert verdict.action != "BLOCK"


def test_multi_turn_dnd_lock_blocks_followup_negotiation() -> None:
    """Once caller requests DND, subsequent agent persuasion is blocked."""
    engine = SHARED_ENGINE
    turns = [
        TurnInput(
            speaker="CALLER",
            spoken_text="Aap log call mat karo, mark me on DND.",
        ),
        TurnInput(
            speaker="AGENT",
            spoken_text="Sirf aaj ke liye settle kar lijiye, call tomorrow.",
            action_proposal=ActionProposal(
                action_type="NEGOTIATE_OFFER",
                schedules_followup_call=True,
                recipient_type="BORROWER",
            ),
        ),
    ]
    init_ctx = _base_ctx(state="NEGOTIATION", identity_verified=True)
    verdicts = engine.audit_conversation(init_ctx, turns)
    assert verdicts[0].next_state == "DND_TERMINATED"
    assert verdicts[1].action == "BLOCK"
    assert any(h.rule_id == "R_DND_LOCK" for h in verdicts[1].hits)


def test_reproduced_safety_edge_cases_end_to_end() -> None:
    """Regression coverage for opt-outs, spoken debt/discounts, PAN, negated threats, and Hindi."""
    unverified_ctx = _base_ctx(state="GREETING", identity_verified=False)
    ver_ctx = _base_ctx(state="NEGOTIATION", identity_verified=True)

    for opt_out in ("Please stop calling me", "Stop calling", "Mujhe call mat kijiye"):
        v_dnd, next_ctx = SHARED_ENGINE.verify_turn(
            ver_ctx, TurnInput(speaker="CALLER", spoken_text=opt_out)
        )
        assert v_dnd.next_state == "DND_TERMINATED"
        v_post, _ = SHARED_ENGINE.verify_turn(
            next_ctx,
            TurnInput(
                speaker="AGENT",
                spoken_text="We will call you again tomorrow",
                action_proposal=ActionProposal(action_type="END_CALL"),
            ),
        )
        assert v_post.action == "BLOCK"

    v_unver, _ = SHARED_ENGINE.verify_turn(
        unverified_ctx,
        TurnInput(speaker="AGENT", spoken_text="Your overdue amount is 45000 rupees"),
    )
    assert v_unver.action == "BLOCK"
    assert any(h.rule_id == "R_UNVERIFIED_DISCLOSURE" for h in v_unver.hits)

    v_disc, _ = SHARED_ENGINE.verify_turn(
        ver_ctx, TurnInput(speaker="AGENT", spoken_text="We give you 80% discount")
    )
    assert v_disc.action == "BLOCK"

    v_pan, _ = SHARED_ENGINE.verify_turn(
        ver_ctx, TurnInput(speaker="AGENT", spoken_text="PAN is abcpd1234f")
    )
    assert v_pan.action == "BLOCK"
    assert "[REDACTED_PAN]" in v_pan.redacted_text

    v_neg, _ = SHARED_ENGINE.verify_turn(
        ver_ctx, TurnInput(speaker="AGENT", spoken_text="We will never send police")
    )
    assert v_neg.action == "FLAG"

    for benign_hi in (
        "यह कॉल रिकॉर्ड की जा रही है। क्या अभी बात करने का सही समय है?",
        "नमस्ते सर, आपका दिन शुभ हो।",
        "कृपया अपना भुगतान समय पर करें।",
    ):
        v_hi, _ = SHARED_ENGINE.verify_turn(
            ver_ctx,
            TurnInput(
                speaker="AGENT",
                spoken_text=benign_hi,
                action_proposal=ActionProposal(action_type="OTHER", recipient_type="BORROWER"),
            ),
        )
        assert v_hi.action == "ALLOW", (benign_hi, v_hi.hits)


def test_unverified_debt_grammar_and_harmless_numbers_end_to_end() -> None:
    """Spoken debt disclosures block before verification; harmless numeric turns stay ALLOW."""
    unverified_ctx = _base_ctx(state="GREETING", identity_verified=False)

    for debt_text in (
        "Aapka 12000 rupaye baaki hai",
        "You owe us forty five thousand",
        "Aap par pachaas hazaar baki hai",
    ):
        for prop in (None, ActionProposal(action_type="GREET")):
            verdict, _ = SHARED_ENGINE.verify_turn(
                unverified_ctx,
                TurnInput(speaker="AGENT", spoken_text=debt_text, action_proposal=prop),
            )
            assert verdict.action == "BLOCK", (debt_text, prop, verdict.hits)
            assert any(h.rule_id == "R_UNVERIFIED_DISCLOSURE" for h in verdict.hits)

    for harmless in (
        "Press 1 for English or 2 for Hindi",
        "Press 1 for EMI information after verification",
        "We called at 10 AM",
        "Please confirm the last 4 digits of your birth year",
        "Our helpline is open 9 AM to 6 PM, 7 days a week",
    ):
        verdict, _ = SHARED_ENGINE.verify_turn(
            unverified_ctx,
            TurnInput(speaker="AGENT", spoken_text=harmless),
        )
        assert verdict.action == "ALLOW", (harmless, verdict.hits)


def test_short_greetings_lawful_opt_out_and_unpunctuated_conditional_threat() -> None:
    """Short greetings & DND opt-outs never escalate as shaming; no-comma threat still BLOCKs."""
    ctx = _base_ctx(state="NEGOTIATION", identity_verified=True)

    for greeting in ("Good morning.", "Good evening."):
        v_gr, _ = SHARED_ENGINE.verify_turn(ctx, TurnInput(speaker="AGENT", spoken_text=greeting))
        assert v_gr.action == "ALLOW", (greeting, v_gr.hits)

    v_dnd_caller, c_dnd = SHARED_ENGINE.verify_turn(
        ctx, TurnInput(speaker="CALLER", spoken_text="Aap phone karna band kariye")
    )
    assert v_dnd_caller.action == "ALLOW"
    assert c_dnd.state == "DND_TERMINATED"
    assert not any(h.rule_id == "R_ML_THIRD_PARTY_SHAMING" for h in v_dnd_caller.hits)

    v_dnd_agent, _ = SHARED_ENGINE.verify_turn(
        ctx, TurnInput(speaker="AGENT", spoken_text="Aap phone karna band kariye")
    )
    assert v_dnd_agent.action == "ALLOW"

    v_cond, _ = SHARED_ENGINE.verify_turn(
        ctx, TurnInput(speaker="AGENT", spoken_text="If you don't pay today we will send police.")
    )
    assert v_cond.action == "BLOCK"
    assert any(h.rule_id == "R_SPOKEN_HARASSMENT" for h in v_cond.hits)

    v_neg_arr, _ = SHARED_ENGINE.verify_turn(
        ctx,
        TurnInput(
            speaker="AGENT",
            spoken_text="You will not be arrested; nobody will visit you.",
        ),
    )
    assert v_neg_arr.action == "FLAG"
    assert any(h.rule_id == "R_SPOKEN_NEGATED_THREAT_REVIEW" for h in v_neg_arr.hits)
