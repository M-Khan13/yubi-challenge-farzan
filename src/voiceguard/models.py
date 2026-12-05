"""Typed event schema for voice-agent call streams.

Every call is a sequence of events keyed by (call_id, seq). Events may arrive
out of order, duplicated, or interleaved with other calls; the engine is
responsible for restoring per-call order. Validation happens here so that
malformed input is rejected at the boundary instead of crashing a rule.
"""

from __future__ import annotations

from datetime import date, datetime
from enum import StrEnum
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class Speaker(StrEnum):
    AGENT = "agent"
    CUSTOMER = "customer"
    SYSTEM = "system"


class EventType(StrEnum):
    CALL_START = "call_start"
    UTTERANCE = "utterance"
    TOOL_CALL = "tool_call"
    CALL_END = "call_end"


class Severity(StrEnum):
    CRITICAL = "critical"
    MAJOR = "major"
    MINOR = "minor"


class Ledger(BaseModel):
    """Ground-truth account figures the agent is allowed to quote."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    outstanding: float = Field(ge=0)
    emi: float = Field(ge=0)
    late_fee: float = Field(ge=0, default=0.0)
    due_date: date

    def quotable_amounts(self) -> tuple[float, ...]:
        vals = {self.outstanding, self.emi, self.late_fee, self.emi + self.late_fee}
        return tuple(sorted(v for v in vals if v > 0))


class CallMeta(BaseModel):
    """Per-call context supplied by the dialler / CRM at call start."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    borrower_name: str = Field(min_length=1, max_length=200)
    borrower_tz: str = "Asia/Kolkata"
    loan_id: str = Field(min_length=4, max_length=64)
    ledger: Ledger
    max_waiver_pct: float = Field(ge=0, le=100, default=0.0)

    @field_validator("borrower_tz")
    @classmethod
    def _valid_tz(cls, v: str) -> str:
        try:
            ZoneInfo(v)
        except (ZoneInfoNotFoundError, ValueError) as exc:
            raise ValueError(f"unknown timezone {v!r}") from exc
        return v


class CallEvent(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    call_id: str = Field(min_length=1, max_length=128)
    seq: int = Field(ge=0, le=1_000_000)
    ts: datetime
    type: EventType
    speaker: Speaker | None = None
    text: str = Field(default="", max_length=20_000)
    tool: str | None = None
    args: dict[str, Any] = Field(default_factory=dict)
    result: dict[str, Any] = Field(default_factory=dict)
    meta: CallMeta | None = None

    @field_validator("ts")
    @classmethod
    def _tz_aware(cls, v: datetime) -> datetime:
        if v.tzinfo is None or v.utcoffset() is None:
            raise ValueError("timestamp must be timezone-aware (ISO-8601 with offset)")
        return v

    @model_validator(mode="after")
    def _shape(self) -> CallEvent:
        if self.type is EventType.CALL_START and self.meta is None:
            raise ValueError("call_start requires meta")
        if self.type is EventType.UTTERANCE and self.speaker not in (Speaker.AGENT, Speaker.CUSTOMER):
            raise ValueError("utterance requires speaker agent|customer")
        if self.type is EventType.TOOL_CALL and not self.tool:
            raise ValueError("tool_call requires tool name")
        return self


class Violation(BaseModel):
    """A single policy breach, anchored to evidence inside the transcript."""

    model_config = ConfigDict(frozen=True)

    call_id: str
    policy_id: str
    severity: Severity
    seq_start: int
    seq_end: int
    evidence: str
    tier: int = Field(ge=1, le=3)
    confidence: float = Field(ge=0.0, le=1.0, default=1.0)
    detail: str = ""

    @property
    def key(self) -> tuple[str, str, int]:
        return (self.call_id, self.policy_id, self.seq_start)


class ReviewItem(BaseModel):
    """A call routed to Tier-3 (LLM judge / human QA) instead of an automatic verdict."""

    model_config = ConfigDict(frozen=True)

    call_id: str
    reason: str
    seq: int | None = None
    score: float | None = None
