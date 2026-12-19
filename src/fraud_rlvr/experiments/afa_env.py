"""Exp 1: Active Feature Acquisition (AFA) Pay-to-Query multi-turn tool environment."""

from __future__ import annotations

from typing import Any

from fraud_rlvr.config import AFAToolCostConfig, RewardConfig
from fraud_rlvr.dossier.serializer import sanitize_untrusted_text
from fraud_rlvr.rewards.verifiable import compute_baseline_reward
from fraud_rlvr.schemas import AFAToolCall, AFATrace


class AFATransactionEnv:
    """Simulates paid enrichment APIs for a single IEEE-CIS transaction."""

    def __init__(self, row: dict[str, Any], cost_cfg: AFAToolCostConfig | None = None) -> None:
        self._row = row
        self._cfg = cost_cfg or AFAToolCostConfig()
        self.trace = AFATrace()
        self.duplicate_calls = 0

    def call_tool(self, tool_name: str) -> dict[str, Any]:
        """Invoke a paid enrichment tool, recording cost, latency, and duplicate usage."""
        if tool_name not in self._cfg.costs_usd:
            raise ValueError(f"Unknown AFA tool: {tool_name}")

        if tool_name in self.trace.unique_tools:
            self.duplicate_calls += 1

        self.trace.calls.append(
            AFAToolCall(
                tool_name=tool_name,
                cost_usd=self._cfg.costs_usd[tool_name],
                latency_ms=self._cfg.latencies_ms[tool_name],
            )
        )

        if tool_name == "check_card_velocity":
            return {
                "card1_tx_count_past": self._row.get("card1_tx_count_past", 0),
                "card1_amt_mean_past": self._row.get("card1_amt_mean_past"),
                "amt_to_card1_mean_ratio": self._row.get("amt_to_card1_mean_ratio", 1.0),
                "card1_secs_since_prev": self._row.get("card1_secs_since_prev"),
                "uid_tx_count_past": self._row.get("uid_tx_count_past", 0),
                "uid_amt_mean_past": self._row.get("uid_amt_mean_past"),
                "amt_to_uid_mean_ratio": self._row.get("amt_to_uid_mean_ratio", 1.0),
            }
        if tool_name == "check_email_domain_graph":
            return {
                "P_emaildomain": sanitize_untrusted_text(self._row.get("P_emaildomain"), 48),
                "R_emaildomain": sanitize_untrusted_text(self._row.get("R_emaildomain"), 48),
                "email_tx_count_past": self._row.get("email_tx_count_past", 0),
            }
        return {
            "DeviceType": sanitize_untrusted_text(self._row.get("DeviceType"), 32),
            "DeviceInfo": sanitize_untrusted_text(self._row.get("DeviceInfo"), 64),
            "id_30": sanitize_untrusted_text(self._row.get("id_30"), 48),
            "id_31": sanitize_untrusted_text(self._row.get("id_31"), 48),
            "device_tx_count_past": self._row.get("device_tx_count_past", 0),
        }


def compute_afa_reward(
    completion: str,
    is_fraud: int,
    transaction_amt: float,
    total_cost_usd: float,
    total_latency_ms: float,
    duplicate_calls: int = 0,
    reward_cfg: RewardConfig | None = None,
    afa_cfg: AFAToolCostConfig | None = None,
) -> float:
    """Base RLCR + dollar reward minus simulated enrichment cost, latency, and duplicate penalty."""
    reward_cfg = reward_cfg or RewardConfig()
    afa_cfg = afa_cfg or AFAToolCostConfig()
    base = compute_baseline_reward(completion, is_fraud, transaction_amt, cfg=reward_cfg)
    if base <= reward_cfg.format_penalty:
        return base
    penalty = (
        afa_cfg.cost_reward_weight * total_cost_usd
        + afa_cfg.latency_reward_weight * total_latency_ms
        + afa_cfg.duplicate_call_penalty * duplicate_calls
    )
    return base - penalty
