"""Core investigation engine combining Stage-1 routing, Exp 1 AFA, ORCA conformal control, and optional vLLM."""

from __future__ import annotations

import logging
import math
import os
import threading
from typing import Any, Literal

import httpx
from pydantic import BaseModel, Field, field_validator, model_validator

from fraud_rlvr.config import AFAToolCostConfig, RouterConfig
from fraud_rlvr.dossier.serializer import (
    SYSTEM_PROMPT_BASELINE,
    sanitize_untrusted_text,
    serialize_full_dossier,
)

logger = logging.getLogger(__name__)
from fraud_rlvr.experiments.afa_env import AFATransactionEnv
from fraud_rlvr.experiments.orca_conformal import OnlineConformalController
from fraud_rlvr.rewards.verifiable import parse_verdict
from fraud_rlvr.schemas import AFAToolCall, DecisionLabel, FraudVerdict


Stage1Route = Literal["FAST_APPROVE", "LLM_GREY_ZONE", "FAST_BLOCK"]


class InvestigateRequest(BaseModel):
    """Transaction payload submitted to `/v1/investigate`."""

    TransactionAmt: float = Field(..., ge=0.0)
    stage1_prob: float = Field(..., ge=0.0, le=1.0)
    ProductCD: str | None = None
    card4: str | None = None
    card6: str | None = None
    P_emaildomain: str | None = None
    R_emaildomain: str | None = None
    DeviceType: str | None = None
    DeviceInfo: str | None = None
    id_30: str | None = None
    id_31: str | None = None
    card1_tx_count_past: int | None = None
    card1_amt_mean_past: float | None = None
    amt_to_card1_mean_ratio: float | None = None
    card1_secs_since_prev: float | None = None
    email_tx_count_past: int | None = None
    device_tx_count_past: int | None = None
    uid_tx_count_past: int | None = None
    uid_amt_mean_past: float | None = None
    amt_to_uid_mean_ratio: float | None = None
    shap_drivers: dict[str, list[str]] | None = None
    use_afa: bool = True


class AFATraceSummary(BaseModel):
    """Cost and latency summary for Exp 1 Active Feature Acquisition."""

    calls: list[AFAToolCall] = Field(default_factory=list)
    total_cost_usd: float = 0.0
    total_latency_ms: float = 0.0
    tools_skipped_pct: float = 1.0


class InvestigateResponse(BaseModel):
    """Full investigation output returned by `/v1/investigate`."""

    verdict: FraudVerdict
    stage1_route: Stage1Route
    orca_decision: DecisionLabel
    orca_tau_block: float
    afa_trace: AFATraceSummary
    sanitized_dossier: str
    inference_backend: str


class ORCAFeedbackRequest(BaseModel):
    """Ground-truth batch feedback for online conformal threshold adaptation."""

    scores: list[float] = Field(..., min_length=1)
    labels: list[Literal[0, 1]] = Field(..., min_length=1)

    @field_validator("scores")
    @classmethod
    def _validate_scores(cls, v: list[float]) -> list[float]:
        for s in v:
            if not math.isfinite(s) or s < 0.0 or s > 1.0:
                raise ValueError("all scores must be finite floats in [0.0, 1.0]")
        return [float(s) for s in v]

    @model_validator(mode="after")
    def _validate_lengths(self) -> ORCAFeedbackRequest:
        if len(self.scores) != len(self.labels):
            raise ValueError("scores and labels must have equal length")
        return self


class ORCAFeedbackResponse(BaseModel):
    """Conformal threshold update summary."""

    tau_block_before: float
    tau_block_after: float
    fp_rate: float
    n_samples: int


class FraudInvestigatorEngine:
    """Orchestrates Stage-1 routing, AFA tool calls, LLM/calibrated scoring, and ORCA control."""

    def __init__(
        self,
        router_cfg: RouterConfig | None = None,
        afa_cfg: AFAToolCostConfig | None = None,
        vllm_base_url: str | None = None,
        vllm_model: str | None = None,
    ) -> None:
        self.router_cfg = router_cfg or RouterConfig()
        self.afa_cfg = afa_cfg or AFAToolCostConfig()
        self.orca = OnlineConformalController(alpha_fp=0.02, lr=0.05, tau_review=0.25)
        self._orca_lock = threading.Lock()
        self.vllm_base_url = vllm_base_url if vllm_base_url is not None else os.getenv("VLLM_BASE_URL")
        self.vllm_model = vllm_model or os.getenv("VLLM_MODEL", "Qwen/Qwen3.5-4B")

    @property
    def mode(self) -> str:
        return "vllm" if self.vllm_base_url else "local_calibrated"

    def route_stage1(self, stage1_prob: float) -> Stage1Route:
        if stage1_prob < self.router_cfg.grey_low:
            return "FAST_APPROVE"
        if stage1_prob > self.router_cfg.grey_high:
            return "FAST_BLOCK"
        return "LLM_GREY_ZONE"

    def _run_vllm(self, sanitized_dossier: str) -> FraudVerdict | None:
        if not self.vllm_base_url:
            return None
        url = f"{self.vllm_base_url.rstrip('/')}/v1/chat/completions"
        payload = {
            "model": self.vllm_model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT_BASELINE},
                {"role": "user", "content": sanitized_dossier},
            ],
            "temperature": 0.1,
            "max_tokens": 256,
        }
        try:
            with httpx.Client(timeout=15.0) as client:
                resp = client.post(url, json=payload)
                resp.raise_for_status()
                content = resp.json()["choices"][0]["message"]["content"]
            return parse_verdict(content)
        except Exception as exc:
            logger.warning("vLLM fallback to local_calibrated: %s", exc)
            return None

    def _local_calibrated_verdict(
        self,
        req: InvestigateRequest,
        stage1_route: Stage1Route,
        used_tools: set[str],
    ) -> FraudVerdict:
        risk = float(req.stage1_prob)
        signals: list[str] = []

        if req.amt_to_card1_mean_ratio is not None and req.amt_to_card1_mean_ratio >= 3.0:
            risk += 0.12
            signals.append(f"amt_to_card1_mean_ratio={req.amt_to_card1_mean_ratio:.2f}")
        if req.amt_to_uid_mean_ratio is not None and req.amt_to_uid_mean_ratio >= 3.0:
            risk += 0.10
            signals.append(f"amt_to_uid_mean_ratio={req.amt_to_uid_mean_ratio:.2f}")
        if req.card1_secs_since_prev is not None and req.card1_secs_since_prev < 120.0:
            risk += 0.08
            signals.append(f"rapid_velocity={req.card1_secs_since_prev:.0f}s")
        if req.TransactionAmt >= 1000.0:
            risk += 0.06
            signals.append(f"high_amt=${req.TransactionAmt:.2f}")

        if not signals:
            signals.append(f"stage1_prob={req.stage1_prob:.3f}")

        risk = max(0.01, min(0.99, risk))
        decision = self.orca.decide_one(risk)
        rationale = (
            f"Stage-1 route {stage1_route} (p={req.stage1_prob:.3f}); "
            f"AFA tools={sorted(used_tools) if used_tools else 'skipped'}; "
            f"ORCA decision={decision} at tau_block={self.orca.tau_block:.3f}."
        )
        return FraudVerdict(
            risk_score=round(risk, 4),
            decision=decision,
            key_signals=signals[:10],
            rationale=rationale,
        )

    def investigate(self, req: InvestigateRequest) -> InvestigateResponse:
        row: dict[str, Any] = req.model_dump()
        stage1_route = self.route_stage1(req.stage1_prob)
        sanitized_drivers: dict[str, list[str]] | None = None
        if req.shap_drivers is not None:
            sanitized_drivers = {
                sanitize_untrusted_text(k, max_len=32): [
                    sanitize_untrusted_text(val, max_len=64) for val in vals
                ]
                for k, vals in req.shap_drivers.items()
            }

        sanitized_dossier = serialize_full_dossier(
            row,
            stage1_prob=req.stage1_prob,
            shap_drivers=sanitized_drivers,
        )

        env = AFATransactionEnv(row, cost_cfg=self.afa_cfg)
        if stage1_route == "LLM_GREY_ZONE" and req.use_afa:
            env.call_tool("check_card_velocity")
            if req.P_emaildomain or req.R_emaildomain:
                env.call_tool("check_email_domain_graph")
            if req.DeviceInfo or req.DeviceType:
                env.call_tool("check_device_identity")

        tools_skipped_pct = (3 - len(env.trace.unique_tools)) / 3.0
        afa_summary = AFATraceSummary(
            calls=env.trace.calls,
            total_cost_usd=round(env.trace.total_cost_usd, 4),
            total_latency_ms=round(env.trace.total_latency_ms, 2),
            tools_skipped_pct=round(tools_skipped_pct, 4),
        )

        backend = "local_calibrated"
        verdict = self._run_vllm(sanitized_dossier) if stage1_route == "LLM_GREY_ZONE" else None
        if verdict is not None:
            backend = "vllm"
        else:
            with self._orca_lock:
                verdict = self._local_calibrated_verdict(req, stage1_route, env.trace.unique_tools)

        with self._orca_lock:
            orca_decision = self.orca.decide_one(verdict.risk_score)
            tau_block = round(self.orca.tau_block, 4)
        return InvestigateResponse(
            verdict=verdict,
            stage1_route=stage1_route,
            orca_decision=orca_decision,
            orca_tau_block=tau_block,
            afa_trace=afa_summary,
            sanitized_dossier=sanitized_dossier,
            inference_backend=backend,
        )

    def apply_orca_feedback(self, req: ORCAFeedbackRequest) -> ORCAFeedbackResponse:
        with self._orca_lock:
            before = self.orca.tau_block
            negatives = [s for s, y in zip(req.scores, req.labels) if int(y) == 0]
            fp_rate = (
                sum(1 for s in negatives if s >= before) / len(negatives)
                if negatives
                else 0.0
            )
            self.orca.update_batch(req.scores, req.labels)
            after = self.orca.tau_block
        return ORCAFeedbackResponse(
            tau_block_before=round(before, 4),
            tau_block_after=round(after, 4),
            fp_rate=round(fp_rate, 4),
            n_samples=len(req.scores),
        )
