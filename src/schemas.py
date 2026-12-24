from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

ActionType = Literal["answer", "escalate", "refuse"]
SeverityLevel = Literal["low", "medium", "high"]


class SupportRequest(BaseModel):
    """Validated incoming customer support message."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    user_message: str = Field(min_length=1, max_length=2000)
    session_id: str = Field(default="default", min_length=1, max_length=64)
    category: str | None = Field(default=None, max_length=64)

    @field_validator("category")
    @classmethod
    def normalize_category(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip().lower()
        return cleaned or None


class CitationRef(BaseModel):
    """Structured reference pointing to a verified knowledge-base entry."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    doc_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    section: str | None = None
    score: float = Field(ge=-1.0, le=1.0)


class EscalationTicket(BaseModel):
    """Structured handoff payload emitted when human triage is required."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    reason: Literal[
        "low_confidence",
        "policy_sensitive",
        "user_requested_human",
        "output_validation_failed",
    ]
    priority: SeverityLevel = "medium"
    summary: str = Field(min_length=1, max_length=300)
    redacted_message: str = Field(min_length=1, max_length=2000)


class GuardrailReport(BaseModel):
    """Outcome of input normalization, safety scanning, and PII redaction."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    blocked: bool
    reason: str | None = None
    triggered_rules: tuple[str, ...] = ()
    pii_detected: tuple[str, ...] = ()
    sanitized_text: str


class SupportResponse(BaseModel):
    """Strict output contract enforced on every ShieldDesk reply."""

    model_config = ConfigDict(extra="forbid")

    action: ActionType
    message: str = Field(min_length=1, max_length=4000)
    confidence: float = Field(ge=0.0, le=1.0)
    citations: list[CitationRef] = Field(default_factory=list)
    escalation: EscalationTicket | None = None
    guardrail_flags: list[str] = Field(default_factory=list)
    latency_ms: float = Field(default=0.0, ge=0.0)

    @model_validator(mode="after")
    def verify_action_invariants(self) -> SupportResponse:
        if self.action == "answer" and not self.citations:
            raise ValueError(
                "Responses with action='answer' must include at least one citation."
            )
        if self.action == "escalate" and self.escalation is None:
            raise ValueError(
                "Responses with action='escalate' must include an escalation ticket."
            )
        if self.action == "refuse" and self.citations:
            raise ValueError(
                "Responses with action='refuse' must not include citations."
            )
        return self