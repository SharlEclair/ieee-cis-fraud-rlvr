"""Strict Pydantic v2 schemas for Fraud RLVR verdicts and Exp 1 AFA tool traces."""

from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, Field, field_validator


DecisionLabel = Literal["APPROVE", "REVIEW", "BLOCK"]


class FraudVerdict(BaseModel):
    """Structured fraud verdict emitted by the RLVR investigator model."""

    risk_score: float = Field(..., ge=0.0, le=1.0, description="Calibrated fraud probability in [0, 1].")
    decision: DecisionLabel = Field(..., description="Actionable payment decision.")
    key_signals: list[str] = Field(default_factory=list, max_length=10)
    rationale: str = Field(..., min_length=1, max_length=1000)

    @field_validator("risk_score")
    @classmethod
    def _reject_non_finite(cls, v: float) -> float:
        if not math.isfinite(v):
            raise ValueError("risk_score must be finite")
        return float(v)


class AFAToolCall(BaseModel):
    """Single paid enrichment tool invocation in Exp 1 Active Feature Acquisition."""

    tool_name: str
    cost_usd: float = Field(..., ge=0.0)
    latency_ms: float = Field(..., ge=0.0)


class AFATrace(BaseModel):
    """Aggregated enrichment trace for a single transaction investigation."""

    calls: list[AFAToolCall] = Field(default_factory=list)

    @property
    def total_cost_usd(self) -> float:
        return sum(c.cost_usd for c in self.calls)

    @property
    def total_latency_ms(self) -> float:
        return sum(c.latency_ms for c in self.calls)

    @property
    def unique_tools(self) -> set[str]:
        return {c.tool_name for c in self.calls}
