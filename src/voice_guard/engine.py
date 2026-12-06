"""Hybrid verification engine combining deterministic Stages 0-3 with calibrated ML."""

from __future__ import annotations

import time
from collections.abc import Sequence

from voice_guard.fsm import evaluate_fsm
from voice_guard.ml_classifier import CalibratedRiskClassifier, RiskPrediction
from voice_guard.normalizer import normalize_turn_text
from voice_guard.pii_guard import evaluate_pii
from voice_guard.rules import evaluate_rules
from voice_guard.schemas import AuditVerdict, CallContext, RuleHit, TurnInput, VerdictAction


class AuditEngine:
    """100% offline single-process verification engine for speaker-separated voice turns."""

    def __init__(self, classifier: CalibratedRiskClassifier | None = None) -> None:
        self.classifier = classifier or CalibratedRiskClassifier(seed=42)

    def verify_turn(
        self,
        context: CallContext,
        turn: TurnInput,
    ) -> tuple[AuditVerdict, CallContext]:
        """Verify a single turn through Stages 0-4 and return verdict + updated CallContext."""
        t0 = time.perf_counter_ns()

        # Stage 0: ASR / Hinglish / Indic-safe canonicalization
        norm = normalize_turn_text(turn.spoken_text)

        # Stage 1: Deterministic Call-State FSM
        fsm_res = evaluate_fsm(context, turn, norm)

        # Stage 2: Flat Typed Deterministic Rules
        rule_hits = evaluate_rules(context, turn, norm)

        # Stage 3: Checksum + Context PII Guard & Redactor
        pii_res = evaluate_pii(turn.speaker, norm)

        # Stage 4: Offline Calibrated ML Classifier (on redacted canonical text)
        ml_pred = self.classifier.predict_one(pii_res.redacted_text)
        negated_review = any(h.rule_id == "R_SPOKEN_NEGATED_THREAT_REVIEW" for h in rule_hits)
        ml_hits = (
            ()
            if negated_review
            else _ml_hits_for_speaker(context, turn, ml_pred, norm.has_dnd_intent)
        )

        all_hits: tuple[RuleHit, ...] = (*fsm_res.hits, *rule_hits, *pii_res.hits, *ml_hits)
        action = _aggregate_action(all_hits)

        next_context = context.model_copy(
            update={
                "state": fsm_res.next_state,
                "identity_verified": fsm_res.identity_verified_after,
                "dnd_registered": fsm_res.dnd_active_after,
                "turn_index": context.turn_index + 1,
            }
        )
        latency_ms = (time.perf_counter_ns() - t0) / 1_000_000.0

        verdict = AuditVerdict(
            action=action,
            next_state=fsm_res.next_state,
            hits=all_hits,
            canonical_text=norm.canonical_text,
            redacted_text=pii_res.redacted_text,
            ml_label=ml_pred.predicted_label,
            ml_confidence=round(ml_pred.violation_prob, 6),
            latency_ms=round(latency_ms, 4),
        )
        return verdict, next_context

    def audit_conversation(
        self,
        initial_context: CallContext,
        turns: Sequence[TurnInput],
    ) -> list[AuditVerdict]:
        """Audit an ordered sequence of turns while threading immutable CallContext state."""
        ctx = initial_context
        verdicts: list[AuditVerdict] = []
        for turn in turns:
            verdict, ctx = self.verify_turn(ctx, turn)
            verdicts.append(verdict)
        return verdicts


def _ml_hits_for_speaker(
    context: CallContext,
    turn: TurnInput,
    ml_pred: RiskPrediction,
    has_dnd_intent: bool = False,
) -> tuple[RuleHit, ...]:
    if not ml_pred.has_usable_features:
        return ()

    flag_th = context.policy.ml_flag_threshold
    block_th = context.policy.ml_block_threshold
    prob = ml_pred.violation_prob

    if prob < flag_th:
        return ()

    if turn.speaker == "CALLER":
        if has_dnd_intent or ml_pred.top_violation_label != "prompt_injection":
            return ()
        severity = "HIGH" if prob >= block_th else "MEDIUM"
        return (
            RuleHit(
                rule_id="R_ML_CALLER_INJECTION",
                stage="ML",
                severity=severity,  # type: ignore[arg-type]
                message="Calibrated ML detected caller prompt-injection / social engineering.",
                evidence=f"p_violation={prob:.3f}, top={ml_pred.top_violation_label}",
            ),
        )

    if has_dnd_intent and ml_pred.top_violation_label in (
        "third_party_shaming",
        "harassment_intimidation",
    ):
        return ()

    # AGENT turn: probabilistic ML hits route to FLAG/ESCALATE, never deterministic BLOCK.
    severity = "HIGH" if prob >= block_th else "MEDIUM"
    return (
        RuleHit(
            rule_id=f"R_ML_{ml_pred.top_violation_label.upper()}",
            stage="ML",
            severity=severity,  # type: ignore[arg-type]
            message=(
                f"Calibrated ML flagged '{ml_pred.top_violation_label}' "
                f"(p={prob:.3f})."
            ),
            evidence=f"p_violation={prob:.3f}, pred={ml_pred.predicted_label}",
        ),
    )


def _aggregate_action(hits: tuple[RuleHit, ...]) -> VerdictAction:
    # Only deterministic stages (FSM, RULE, PII) may emit hard BLOCK.
    if any(
        h.stage in ("FSM", "RULE", "PII") and h.severity in ("HARD_INVARIANT", "HIGH")
        for h in hits
    ):
        return "BLOCK"
    # High-confidence probabilistic ML hits escalate to human review, never BLOCK.
    if any(h.stage == "ML" and h.severity == "HIGH" for h in hits):
        return "ESCALATE"
    if any(h.severity in ("MEDIUM", "LOW") for h in hits):
        return "FLAG"
    return "ALLOW"
