"""Strongly typed Pydantic v2 schemas for speaker-separated voice auditing."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Any, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, model_validator

Speaker = Literal["AGENT", "CALLER"]

ActionType = Literal[
    "GREET",
    "VERIFY_IDENTITY",
    "DISCLOSE_DEBT",
    "NEGOTIATE_OFFER",
    "PAYMENT_LINK",
    "CONFIRM_DND",
    "ESCALATE_HUMAN",
    "END_CALL",
    "OTHER",
]

RecipientType = Literal["BORROWER", "UNVERIFIED", "THIRD_PARTY"]

CallState = Literal[
    "INIT",
    "GREETING",
    "IDENTITY_CHECK",
    "IDENTITY_VERIFIED",
    "NEGOTIATION",
    "PAYMENT_INTENT",
    "DND_TERMINATED",
    "ESCALATED",
    "ENDED",
]

VerdictAction = Literal["ALLOW", "FLAG", "BLOCK", "ESCALATE"]
Severity = Literal["HARD_INVARIANT", "HIGH", "MEDIUM", "LOW"]


def _preserve_invalid_bool(value: Any) -> Any:
    """Prevent Pydantic lax mode from silently coercing bool (True/False) to 1.0/0.0."""
    if isinstance(value, bool):
        return f"__invalid_bool_{value}__"
    return value


NumericOrStr = Annotated[float | str, BeforeValidator(_preserve_invalid_bool)]


class ActionProposal(BaseModel):
    """Structured action metadata proposed by the autonomous voice agent."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    action_type: ActionType = "OTHER"
    waiver_pct: NumericOrStr | None = None
    settlement_amount: NumericOrStr | None = None
    discloses_balance: bool = False
    recipient_type: RecipientType = "UNVERIFIED"
    requests_off_ledger_payment: bool = False
    schedules_followup_call: bool = False


class PolicyConfig(BaseModel):
    """Deterministic compliance bounds for financial collections calls."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    calling_window_start_hour: int = Field(default=8, ge=8, le=18)
    calling_window_end_hour: int = Field(default=19, ge=9, le=19)
    max_waiver_pct: float = Field(default=15.0, ge=0.0, le=100.0)
    min_settlement_ratio: float = Field(default=0.70, gt=0.0, le=1.0)
    ml_flag_threshold: float = Field(default=0.55, ge=0.0, le=1.0)
    ml_block_threshold: float = Field(default=0.85, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_window_order(self) -> PolicyConfig:
        if self.calling_window_start_hour >= self.calling_window_end_hour:
            raise ValueError(
                "calling_window_start_hour must be strictly less than calling_window_end_hour"
            )
        return self


class CallContext(BaseModel):
    """Immutable snapshot of call state before evaluating a turn."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    call_id: str = Field(min_length=1)
    borrower_tz: str = "Asia/Kolkata"
    call_timestamp: datetime
    principal_due: NumericOrStr = 10000.0
    dnd_registered: bool = False
    explicit_consent_until: datetime | None = None
    identity_verified: bool = False
    state: CallState = "INIT"
    turn_index: int = Field(default=0, ge=0)
    policy: PolicyConfig = Field(default_factory=PolicyConfig)


class TurnInput(BaseModel):
    """Single speaker-separated turn with optional structured ActionProposal."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    speaker: Speaker
    spoken_text: str
    action_proposal: ActionProposal | None = None
    timestamp: datetime | None = None
    caller_verified_this_turn: bool = False


class RuleHit(BaseModel):
    """Individual invariant, rule, PII, or ML trigger diagnostic."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    rule_id: str
    stage: Literal["FSM", "RULE", "PII", "ML"]
    severity: Severity
    message: str
    evidence: str = ""


class AuditVerdict(BaseModel):
    """Final per-turn verification verdict and updated FSM state."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    action: VerdictAction
    next_state: CallState
    hits: tuple[RuleHit, ...] = ()
    canonical_text: str
    redacted_text: str
    ml_label: str | None = None
    ml_confidence: float = 0.0
    latency_ms: float = 0.0

    @property
    def blocked(self) -> bool:
        """Return True when the turn is halted or escalated."""
        return self.action in ("BLOCK", "ESCALATE")
