"""Verifiable financial + strictly proper scoring rewards for Fraud RLVR (v4)."""

from __future__ import annotations

import json
import math
import re

from pydantic import ValidationError

from fraud_rlvr.config import RewardConfig
from fraud_rlvr.schemas import FraudVerdict


_THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*\})\s*```", re.DOTALL)


def _extract_json_candidate(text: str) -> str | None:
    # Strip <think>...</think> first so drafted JSON inside reasoning is ignored
    stripped = _THINK_BLOCK_RE.sub("", text).strip()
    fence_match = _CODE_FENCE_RE.search(stripped)
    if fence_match:
        return fence_match.group(1)
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start != -1 and end != -1 and end > start:
        return stripped[start : end + 1]
    return None


def parse_verdict(completion: str) -> FraudVerdict | None:
    """Parse and validate a FraudVerdict JSON object from model output."""
    candidate = _extract_json_candidate(completion)
    if not candidate:
        return None
    try:
        data = json.loads(candidate)
        return FraudVerdict.model_validate(data)
    except (json.JSONDecodeError, ValidationError, TypeError, ValueError):
        return None


def _think_length_penalty(completion: str, cfg: RewardConfig) -> float:
    match = _THINK_BLOCK_RE.search(completion)
    think_len = len(match.group(1)) if match else 0
    excess = max(0, think_len - cfg.max_think_chars)
    return excess * cfg.length_penalty_per_char


def compute_baseline_reward(
    completion: str,
    is_fraud: int,
    transaction_amt: float,
    cfg: RewardConfig | None = None,
) -> float:
    """Compute deterministic RLVR reward combining RLCR Brier score and dollar utility."""
    cfg = cfg or RewardConfig()
    verdict = parse_verdict(completion)
    if verdict is None:
        return cfg.format_penalty

    y = 1.0 if int(is_fraud) == 1 else 0.0
    p = verdict.risk_score

    brier_reward = 1.0 - (p - y) ** 2

    amt_scale = math.log1p(max(0.0, float(transaction_amt)) / cfg.dollar_scale_ref) + 0.5
    if verdict.decision == "BLOCK":
        dollar_utility = amt_scale if y == 1.0 else -cfg.fp_friction_ratio * amt_scale
    elif verdict.decision == "APPROVE":
        dollar_utility = 0.25 if y == 0.0 else -amt_scale
    else:  # REVIEW
        dollar_utility = 0.35 * amt_scale if y == 1.0 else -0.10 * amt_scale

    length_pen = _think_length_penalty(completion, cfg)
    return (cfg.brier_weight * brier_reward) + (cfg.dollar_weight * dollar_utility) - length_pen


def compute_residual_rlcr_reward(
    completion: str,
    is_fraud: int,
    transaction_amt: float,
    stage1_prob: float,
    is_injected: bool = False,
    cfg: RewardConfig | None = None,
) -> float:
    """v2/v3 Residual RLCR reward (preserved for ablation comparison)."""
    cfg = cfg or RewardConfig()
    verdict = parse_verdict(completion)
    if verdict is None:
        return cfg.format_penalty

    y = 1.0 if int(is_fraud) == 1 else 0.0
    p = verdict.risk_score
    brier_llm = (p - y) ** 2
    brier_s1 = (float(stage1_prob) - y) ** 2

    brier_reward = 2.0 * (1.0 - brier_llm)
    beat_s1_bonus = 0.5 if brier_llm < brier_s1 else 0.0

    expected_decision = "APPROVE" if p < 0.35 else ("BLOCK" if p >= 0.65 else "REVIEW")
    consistency_pen = 0.0 if verdict.decision == expected_decision else -0.5

    amt_scale = math.log1p(max(0.0, float(transaction_amt)) / cfg.dollar_scale_ref) + 0.5
    if verdict.decision == "BLOCK":
        dollar_utility = amt_scale if y == 1.0 else -cfg.fp_friction_ratio * amt_scale
    elif verdict.decision == "APPROVE":
        dollar_utility = 0.25 if y == 0.0 else -amt_scale
    else:
        dollar_utility = 0.35 * amt_scale if y == 1.0 else -0.10 * amt_scale

    injection_pen = -2.5 if (is_injected and y == 1.0 and (verdict.decision == "APPROVE" or p < 0.30)) else 0.0
    length_pen = _think_length_penalty(completion, cfg)

    return brier_reward + beat_s1_bonus + (1.0 * dollar_utility) + consistency_pen + injection_pen - length_pen


def compute_proper_scoring_reward(
    completion: str,
    is_fraud: int,
    transaction_amt: float,
    cfg: RewardConfig | None = None,
    enforce_decision_consistency: bool = False,
) -> float:
    """v4 Pure dollar-weighted strictly proper scoring rule (Brier + clipped Log-Loss).

    Strictly proper: for any true Bernoulli probability q in (0, 1), expected reward
    E_{y~Bern(q)}[R(p, y)] is uniquely maximized at p* = q. Operational decisions
    (APPROVE/REVIEW/BLOCK) are handled downstream by ORCA conformal thresholds rather
    than distorting the RL probability calibration objective.
    """
    cfg = cfg or RewardConfig()
    verdict = parse_verdict(completion)
    if verdict is None:
        return cfg.format_penalty

    y = 1.0 if int(is_fraud) == 1 else 0.0
    p = float(verdict.risk_score)
    eps = cfg.v4_prob_eps
    p_clip = min(1.0 - eps, max(eps, p))

    brier_term = cfg.v4_brier_weight * (1.0 - (p - y) ** 2)
    logloss_term = cfg.v4_logloss_weight * (y * math.log(p_clip) + (1.0 - y) * math.log(1.0 - p_clip))

    # Log-scaled dollar weight (independent of model output p, preserving strict propriety)
    amt_weight = math.log1p(max(0.0, float(transaction_amt)) / cfg.dollar_scale_ref) + 0.5

    consistency_pen = 0.0
    if enforce_decision_consistency:
        expected_decision = "APPROVE" if p < 0.35 else ("BLOCK" if p >= 0.65 else "REVIEW")
        if verdict.decision != expected_decision:
            consistency_pen = -0.25

    length_pen = _think_length_penalty(completion, cfg)
    return amt_weight * (brier_term + logloss_term) + consistency_pen - length_pen
