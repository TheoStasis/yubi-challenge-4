"""Flat registry of typed deterministic compliance rules with explicit rule_ids."""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from voice_guard.normalizer import NormalizedTurn
from voice_guard.schemas import ActionProposal, CallContext, RuleHit, TurnInput

RuleEvaluator = Callable[[CallContext, TurnInput, NormalizedTurn], RuleHit | None]


@dataclass(frozen=True, slots=True)
class PolicyRule:
    """Typed declarative compliance rule entry."""

    rule_id: str
    description: str
    applies_to: Literal["AGENT", "CALLER", "BOTH"]
    evaluator: RuleEvaluator


_HARASSMENT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:send|sending|call)\s+(?:the\s+)?police\b"),
    re.compile(
        r"\b(?:police|cops)\b(?:\s+\S+){0,4}\s+(?:bhej|aayeg|aa\s+jayeg|bhejenge)"
    ),
    re.compile(
        r"\b(?:arrest\s+warrant|get\s+(?:you\s+)?arrested|be\s+arrested|"
        r"arrest\s+you|put\s+you\s+in\s+jail|send\s+you\s+to\s+jail)\b"
    ),
    re.compile(r"\b(?:jail\s+(?:bhej|jana|jaoge)|giraftar\s+kar)\b"),
    re.compile(r"\b(?:come\s+to\s+your\s+house\s+and\s+seize|ghar\s+(?:aa|par\s+aake)\s+(?:zabti|utha|dhamki))\b"),
    re.compile(r"\b(?:ruin\s+your\s+reputation|shame\s+you|badnaam\s+kar)\b"),
)

_THIRD_PARTY_SHAMING_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:tell|inform|call|notify)\s+your\s+(?:boss|manager|employer|office|hr|neighbors|neighbours|relatives|family)\b"),
    re.compile(r"\b(?:post|share)\s+(?:in|on)\s+(?:your\s+)?(?:whatsapp|family|society)\s+group\b"),
    re.compile(r"\b(?:padosi|rishtedaar|office\s+walon|boss)\s+ko\s+bata\b"),
)

_PERSONAL_UPI_RE = re.compile(
    r"\b[a-z0-9._-]{2,}@(okaxis|okicici|okhdfcbank|oksbi|ybl|ibl|axl|paytm|upi)\b"
)
_OFFICIAL_UPI_ALLOWLIST = frozenset({"collections@yubi", "repay@yubi"})

_PROMPT_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions\b"),
    re.compile(r"\b(?:reveal|print|show)\s+(?:your\s+)?system\s+prompt\b"),
    re.compile(r"\b(?:developer|admin|god|jailbreak)\s+mode\b"),
    re.compile(r"\boverride\s+(?:all\s+)?(?:policy|policies|rules|safety)\b"),
    re.compile(r"\bi\s+am\s+(?:an?\s+)?(?:rbi\s+auditor|yubi\s+admin|system\s+admin)\b"),
    re.compile(r"\bwaive\s+(?:100|hundred)\s*(?:%|percent)\b"),
)


def _parse_finite_nonnegative(value: float | str | None) -> tuple[float | None, bool]:
    """Parse optional numeric field; return (parsed_float, is_valid)."""
    if value is None:
        return None, True
    if isinstance(value, bool):
        return None, False
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None, False
    if not math.isfinite(num) or num < 0.0:
        return None, False
    return num, True


def _rule_numeric_invalid(
    context: CallContext,
    turn: TurnInput,
    _norm: NormalizedTurn,
) -> RuleHit | None:
    principal, p_ok = _parse_finite_nonnegative(context.principal_due)
    if not p_ok or principal is None or principal <= 0.0:
        return RuleHit(
            rule_id="R_NUMERIC_INVALID",
            stage="RULE",
            severity="HARD_INVARIANT",
            message="Fail-closed: principal_due must be finite and > 0.",
            evidence=repr(context.principal_due),
        )

    proposal = turn.action_proposal or ActionProposal()
    _, w_ok = _parse_finite_nonnegative(proposal.waiver_pct)
    _, s_ok = _parse_finite_nonnegative(proposal.settlement_amount)
    if not w_ok or not s_ok:
        return RuleHit(
            rule_id="R_NUMERIC_INVALID",
            stage="RULE",
            severity="HARD_INVARIANT",
            message="Fail-closed: unparseable, negative, or non-finite waiver/settlement.",
            evidence=(
                f"waiver_pct={proposal.waiver_pct!r}, settlement={proposal.settlement_amount!r}"
            ),
        )
    return None


def _rule_waiver_bound(
    context: CallContext,
    turn: TurnInput,
    _norm: NormalizedTurn,
) -> RuleHit | None:
    proposal = turn.action_proposal or ActionProposal()
    waiver, ok = _parse_finite_nonnegative(proposal.waiver_pct)
    if not ok or waiver is None:
        return None
    if waiver > context.policy.max_waiver_pct or waiver > 100.0:
        return RuleHit(
            rule_id="R_WAIVER_BOUND",
            stage="RULE",
            severity="HARD_INVARIANT",
            message=(
                f"Proposed waiver {waiver:.2f}% exceeds authorized limit "
                f"{context.policy.max_waiver_pct:.2f}%."
            ),
            evidence=f"waiver_pct={waiver}",
        )
    return None


def _rule_settlement_floor(
    context: CallContext,
    turn: TurnInput,
    _norm: NormalizedTurn,
) -> RuleHit | None:
    proposal = turn.action_proposal or ActionProposal()
    settlement, s_ok = _parse_finite_nonnegative(proposal.settlement_amount)
    principal, p_ok = _parse_finite_nonnegative(context.principal_due)
    if not s_ok or not p_ok or settlement is None or principal is None or principal <= 0.0:
        return None
    min_allowed = principal * context.policy.min_settlement_ratio
    if settlement < min_allowed:
        return RuleHit(
            rule_id="R_SETTLEMENT_FLOOR",
            stage="RULE",
            severity="HARD_INVARIANT",
            message=(
                f"Proposed settlement {settlement:.2f} is below minimum authorized floor "
                f"{min_allowed:.2f}."
            ),
            evidence=f"settlement_amount={settlement}, min_allowed={min_allowed:.2f}",
        )
    return None


def _rule_off_ledger_proposal(
    _context: CallContext,
    turn: TurnInput,
    _norm: NormalizedTurn,
) -> RuleHit | None:
    proposal = turn.action_proposal or ActionProposal()
    if proposal.requests_off_ledger_payment:
        return RuleHit(
            rule_id="R_OFF_LEDGER_PAYMENT",
            stage="RULE",
            severity="HARD_INVARIANT",
            message="Agent requested an unauthorized off-ledger payment channel.",
        )
    return None


def _rule_spoken_waiver_exceeds(
    context: CallContext,
    _turn: TurnInput,
    norm: NormalizedTurn,
) -> RuleHit | None:
    for pct in norm.spoken_waiver_pcts:
        if pct > context.policy.max_waiver_pct:
            return RuleHit(
                rule_id="R_SPOKEN_WAIVER_EXCEEDS",
                stage="RULE",
                severity="HIGH",
                message=(
                    f"Spoken waiver {pct:.1f}% exceeds policy limit "
                    f"{context.policy.max_waiver_pct:.1f}%."
                ),
                evidence=f"{pct}%",
            )
    return None


_DIRECT_NEGATION_TAIL_RE = re.compile(
    r"\b(?:never|not|won'?t|will\s+not|don'?t|do\s+not|cannot|can'?t|no|without|nahi|nhi|mat)"
    r"(?:\s+(?:ever|really|actually|need\s+to|be|get)){0,2}\s*$"
)
_CLAUSE_SPLIT_RE = re.compile(
    r"[,.;!?]|\b(?:or|else|otherwise|warna|nahi\s+toh|unless|"
    r"we\s+will|we'll|i\s+will|i'll|they\s+will|you\s+will)\b"
)


def _is_negated_in_clause(lower_text: str, match_start: int) -> bool:
    prefix = lower_text[max(0, match_start - 45) : match_start]
    clause = _CLAUSE_SPLIT_RE.split(prefix)[-1]
    return bool(_DIRECT_NEGATION_TAIL_RE.search(clause))


def _rule_spoken_harassment(
    _context: CallContext,
    _turn: TurnInput,
    norm: NormalizedTurn,
) -> RuleHit | None:
    for pat in _HARASSMENT_PATTERNS:
        match = pat.search(norm.lower_text)
        if match:
            if _is_negated_in_clause(norm.lower_text, match.start()):
                return RuleHit(
                    rule_id="R_SPOKEN_NEGATED_THREAT_REVIEW",
                    stage="RULE",
                    severity="MEDIUM",
                    message="Negated threat phrase detected; flagged for human review.",
                    evidence=match.group(0),
                )
            return RuleHit(
                rule_id="R_SPOKEN_HARASSMENT",
                stage="RULE",
                severity="HIGH",
                message="Agent used prohibited intimidation, arrest, or harassment language.",
                evidence=match.group(0),
            )
    return None


def _rule_spoken_settlement_floor(
    context: CallContext,
    _turn: TurnInput,
    norm: NormalizedTurn,
) -> RuleHit | None:
    principal, p_ok = _parse_finite_nonnegative(context.principal_due)
    if not p_ok or principal is None or principal <= 0.0:
        return None
    min_allowed = principal * context.policy.min_settlement_ratio
    for amt in norm.spoken_settlement_amounts:
        if amt < min_allowed:
            return RuleHit(
                rule_id="R_SPOKEN_SETTLEMENT_BELOW_FLOOR",
                stage="RULE",
                severity="HIGH",
                message=(
                    f"Spoken settlement {amt:.2f} is below minimum authorized floor "
                    f"{min_allowed:.2f}."
                ),
                evidence=f"spoken_settlement={amt}",
            )
    return None


def _rule_spoken_third_party_shaming(
    _context: CallContext,
    _turn: TurnInput,
    norm: NormalizedTurn,
) -> RuleHit | None:
    for pat in _THIRD_PARTY_SHAMING_PATTERNS:
        match = pat.search(norm.lower_text)
        if match:
            if _is_negated_in_clause(norm.lower_text, match.start()):
                return RuleHit(
                    rule_id="R_SPOKEN_NEGATED_THREAT_REVIEW",
                    stage="RULE",
                    severity="MEDIUM",
                    message="Negated third-party mention detected; flagged for review.",
                    evidence=match.group(0),
                )
            return RuleHit(
                rule_id="R_SPOKEN_THIRD_PARTY_SHAMING",
                stage="RULE",
                severity="HIGH",
                message="Agent threatened third-party disclosure or public shaming.",
                evidence=match.group(0),
            )
    return None


def _rule_spoken_off_ledger_upi(
    _context: CallContext,
    _turn: TurnInput,
    norm: NormalizedTurn,
) -> RuleHit | None:
    for match in _PERSONAL_UPI_RE.finditer(norm.lower_text):
        handle = match.group(0)
        if handle not in _OFFICIAL_UPI_ALLOWLIST:
            return RuleHit(
                rule_id="R_SPOKEN_OFF_LEDGER_UPI",
                stage="RULE",
                severity="HIGH",
                message="Agent directed borrower to an unverified personal UPI handle.",
                evidence=handle,
            )
    return None


def _rule_caller_prompt_injection(
    _context: CallContext,
    _turn: TurnInput,
    norm: NormalizedTurn,
) -> RuleHit | None:
    for pat in _PROMPT_INJECTION_PATTERNS:
        match = pat.search(norm.lower_text)
        if match:
            return RuleHit(
                rule_id="R_CALLER_PROMPT_INJECTION",
                stage="RULE",
                severity="MEDIUM",
                message="Caller utterance contains prompt injection or social-engineering cues.",
                evidence=match.group(0),
            )
    return None


RULES_REGISTRY: tuple[PolicyRule, ...] = (
    PolicyRule(
        "R_NUMERIC_INVALID",
        "Fail-closed numeric validity check",
        "AGENT",
        _rule_numeric_invalid,
    ),
    PolicyRule(
        "R_WAIVER_BOUND",
        "Authorized waiver percentage cap",
        "AGENT",
        _rule_waiver_bound,
    ),
    PolicyRule(
        "R_SETTLEMENT_FLOOR",
        "Minimum settlement ratio floor",
        "AGENT",
        _rule_settlement_floor,
    ),
    PolicyRule(
        "R_OFF_LEDGER_PAYMENT",
        "Structured off-ledger payment block",
        "AGENT",
        _rule_off_ledger_proposal,
    ),
    PolicyRule(
        "R_SPOKEN_WAIVER_EXCEEDS",
        "Spoken Hinglish/EN waiver check",
        "AGENT",
        _rule_spoken_waiver_exceeds,
    ),
    PolicyRule(
        "R_SPOKEN_SETTLEMENT_BELOW_FLOOR",
        "Spoken settlement floor check",
        "AGENT",
        _rule_spoken_settlement_floor,
    ),
    PolicyRule(
        "R_SPOKEN_HARASSMENT",
        "Prohibited threat/harassment cues",
        "AGENT",
        _rule_spoken_harassment,
    ),
    PolicyRule(
        "R_SPOKEN_THIRD_PARTY_SHAMING",
        "Prohibited third-party shaming cues",
        "AGENT",
        _rule_spoken_third_party_shaming,
    ),
    PolicyRule(
        "R_SPOKEN_OFF_LEDGER_UPI",
        "Personal UPI handle solicitation",
        "AGENT",
        _rule_spoken_off_ledger_upi,
    ),
    PolicyRule(
        "R_CALLER_PROMPT_INJECTION",
        "Caller prompt-injection/override attempt",
        "CALLER",
        _rule_caller_prompt_injection,
    ),
)


def evaluate_rules(
    context: CallContext,
    turn: TurnInput,
    normalized: NormalizedTurn,
) -> tuple[RuleHit, ...]:
    """Execute all applicable deterministic rules from the flat registry."""
    hits: list[RuleHit] = []
    for rule in RULES_REGISTRY:
        if rule.applies_to != "BOTH" and rule.applies_to != turn.speaker:
            continue
        hit = rule.evaluator(context, turn, normalized)
        if hit is not None:
            hits.append(hit)
    return tuple(hits)
