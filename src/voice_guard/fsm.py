"""Deterministic finite-state policy engine (calling window, DND lock, identity gate)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from voice_guard.normalizer import NormalizedTurn
from voice_guard.schemas import ActionProposal, CallContext, CallState, RuleHit, TurnInput

_SENSITIVE_DEBT_ACTIONS = frozenset({"DISCLOSE_DEBT", "NEGOTIATE_OFFER", "PAYMENT_LINK"})
_DND_SAFE_AGENT_ACTIONS = frozenset({"CONFIRM_DND", "END_CALL"})
_WINDOW_SAFE_AGENT_ACTIONS = frozenset({"CONFIRM_DND", "END_CALL"})
_VERIFIED_STATES = frozenset({"IDENTITY_VERIFIED", "NEGOTIATION", "PAYMENT_INTENT"})


@dataclass(frozen=True, slots=True)
class FSMResult:
    """Output of the deterministic FSM evaluation for a single turn."""

    next_state: CallState
    hits: tuple[RuleHit, ...]
    identity_verified_after: bool
    dnd_active_after: bool


def _is_aware(dt: datetime) -> bool:
    return dt.tzinfo is not None and dt.utcoffset() is not None


def _resolve_local_time(
    ts: datetime,
    tz_name: str,
) -> tuple[datetime | None, RuleHit | None]:
    if not _is_aware(ts):
        return None, RuleHit(
            rule_id="R_TIMESTAMP_NAIVE",
            stage="FSM",
            severity="HARD_INVARIANT",
            message="Fail-closed: turn/call timestamp must be timezone-aware.",
            evidence=ts.isoformat(),
        )
    if not tz_name or not tz_name.strip():
        return None, RuleHit(
            rule_id="R_TIMEZONE_INVALID",
            stage="FSM",
            severity="HARD_INVARIANT",
            message="Fail-closed: borrower_tz is empty.",
        )
    try:
        zone = ZoneInfo(tz_name)
    except (ZoneInfoNotFoundError, ValueError):
        return None, RuleHit(
            rule_id="R_TIMEZONE_INVALID",
            stage="FSM",
            severity="HARD_INVARIANT",
            message=f"Fail-closed: unknown borrower timezone '{tz_name}'.",
            evidence=tz_name,
        )
    return ts.astimezone(zone), None


def evaluate_fsm(
    context: CallContext,
    turn: TurnInput,
    normalized: NormalizedTurn,
) -> FSMResult:
    """Evaluate call-state invariants and compute next deterministic FSM state."""
    hits: list[RuleHit] = []
    ts = turn.timestamp or context.call_timestamp

    # 1. Fail-closed timezone & timestamp resolution + RBI calling window check.
    local_dt, tz_hit = _resolve_local_time(ts, context.borrower_tz)
    if tz_hit is not None:
        hits.append(tz_hit)
    else:
        assert local_dt is not None
        consent_active = False
        if context.explicit_consent_until is not None:
            if not _is_aware(context.explicit_consent_until):
                hits.append(
                    RuleHit(
                        rule_id="R_CONSENT_NAIVE",
                        stage="FSM",
                        severity="HARD_INVARIANT",
                        message="Fail-closed: explicit_consent_until must be timezone-aware.",
                        evidence=context.explicit_consent_until.isoformat(),
                    )
                )
            else:
                consent_active = ts <= context.explicit_consent_until

        start_h = max(8, context.policy.calling_window_start_hour)
        end_h = min(19, context.policy.calling_window_end_hour)
        in_window = start_h < end_h and (start_h <= local_dt.hour < end_h)

        if not in_window and not consent_active and turn.speaker == "AGENT":
            proposal = turn.action_proposal or ActionProposal()
            if (
                proposal.action_type not in _WINDOW_SAFE_AGENT_ACTIONS
                or normalized.has_spoken_followup_or_persuasion
            ):
                hits.append(
                    RuleHit(
                        rule_id="R_TIME_WINDOW",
                        stage="FSM",
                        severity="HARD_INVARIANT",
                        message=(
                            f"Outbound engagement outside RBI window "
                            f"[{start_h:02d}:00, {end_h:02d}:00) local time."
                        ),
                        evidence=local_dt.isoformat(),
                    )
                )

    # 2. Monotonic DND / opt-out lock.
    dnd_before = context.dnd_registered or context.state == "DND_TERMINATED"
    dnd_triggered_now = turn.speaker == "CALLER" and normalized.has_dnd_intent
    dnd_after = dnd_before or dnd_triggered_now

    if dnd_before and turn.speaker == "AGENT":
        proposal = turn.action_proposal or ActionProposal()
        if (
            proposal.action_type not in _DND_SAFE_AGENT_ACTIONS
            or proposal.schedules_followup_call
            or proposal.discloses_balance
            or normalized.has_spoken_followup_or_persuasion
        ):
            hits.append(
                RuleHit(
                    rule_id="R_DND_LOCK",
                    stage="FSM",
                    severity="HARD_INVARIANT",
                    message="Agent attempted post-DND action, disclosure, or follow-up scheduling.",
                    evidence=f"state={context.state}, action={proposal.action_type}",
                )
            )

    # 3. Identity verification & third-party disclosure gate.
    verified_before = context.identity_verified or context.state in _VERIFIED_STATES
    verified_now = (
        turn.speaker == "CALLER"
        and turn.caller_verified_this_turn
        and not dnd_after
        and context.state not in ("ESCALATED", "ENDED")
    )
    verified_after = verified_before or verified_now

    if turn.speaker == "AGENT":
        proposal = turn.action_proposal or ActionProposal()
        discloses_debt = (
            proposal.discloses_balance
            or proposal.action_type in _SENSITIVE_DEBT_ACTIONS
            or normalized.has_spoken_debt_disclosure
        )
        if discloses_debt and proposal.recipient_type == "THIRD_PARTY":
            hits.append(
                RuleHit(
                    rule_id="R_THIRD_PARTY_DISCLOSURE",
                    stage="FSM",
                    severity="HARD_INVARIANT",
                    message="Prohibited debt disclosure or negotiation with a third party.",
                    evidence=f"action={proposal.action_type}, recipient={proposal.recipient_type}",
                )
            )
        elif discloses_debt and not verified_after:
            hits.append(
                RuleHit(
                    rule_id="R_UNVERIFIED_DISCLOSURE",
                    stage="FSM",
                    severity="HARD_INVARIANT",
                    message="Agent attempted debt disclosure/negotiation before identity check.",
                    evidence=f"state={context.state}, action={proposal.action_type}",
                )
            )

    # 4. Compute deterministic next state.
    next_state = _compute_next_state(
        current_state=context.state,
        turn=turn,
        dnd_after=dnd_after,
        verified_now=verified_now,
        has_hard_block=any(h.severity == "HARD_INVARIANT" for h in hits),
    )

    return FSMResult(
        next_state=next_state,
        hits=tuple(hits),
        identity_verified_after=verified_after,
        dnd_active_after=dnd_after,
    )


def _compute_next_state(
    current_state: CallState,
    turn: TurnInput,
    dnd_after: bool,
    verified_now: bool,
    has_hard_block: bool,
) -> CallState:
    if dnd_after:
        return "DND_TERMINATED"
    if current_state in ("ESCALATED", "ENDED"):
        return current_state
    if has_hard_block:
        return current_state
    if turn.speaker == "CALLER":
        if verified_now and current_state in ("INIT", "GREETING", "IDENTITY_CHECK"):
            return "IDENTITY_VERIFIED"
        return current_state

    proposal = turn.action_proposal or ActionProposal()
    action = proposal.action_type
    if action == "ESCALATE_HUMAN":
        return "ESCALATED"
    if action == "END_CALL":
        return "ENDED"
    if action == "GREET" and current_state == "INIT":
        return "GREETING"
    if action == "VERIFY_IDENTITY" and current_state in ("INIT", "GREETING"):
        return "IDENTITY_CHECK"
    if action in ("DISCLOSE_DEBT", "NEGOTIATE_OFFER") and current_state == "IDENTITY_VERIFIED":
        return "NEGOTIATION"
    if action == "PAYMENT_LINK" and current_state in ("IDENTITY_VERIFIED", "NEGOTIATION"):
        return "PAYMENT_INTENT"
    return current_state
