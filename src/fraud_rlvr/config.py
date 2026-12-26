"""Typed configuration objects for IEEE-CIS splits, routing, RLVR rewards, and AFA costs."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class SplitConfig:
    """Strict chronological week boundaries derived from TransactionDT."""

    dt_origin_seconds: int = 86400
    week_seconds: int = 7 * 86400
    train_max_week: int = 17
    val_min_week: int = 18
    val_max_week: int = 20
    test_id_min_week: int = 21
    test_id_max_week: int = 23
    test_drift_min_week: int = 24


@dataclass(frozen=True)
class RouterConfig:
    """Stage-1 GBDT grey-zone routing thresholds."""

    grey_low: float = 0.05
    grey_high: float = 0.85


@dataclass(frozen=True)
class RewardConfig:
    """Deterministic RLCR + dollar-weighted RLVR reward hyperparameters."""

    brier_weight: float = 1.0
    dollar_weight: float = 1.0
    fp_friction_ratio: float = 0.35
    dollar_scale_ref: float = 200.0
    format_penalty: float = -2.0
    max_think_chars: int = 1800
    length_penalty_per_char: float = 0.0005
    # v4 strictly proper scoring rule weights (Brier + log-loss, dollar-weighted)
    v4_brier_weight: float = 2.0
    v4_logloss_weight: float = 0.5
    v4_prob_eps: float = 1e-4


@dataclass(frozen=True)
class AFAToolCostConfig:
    """Simulated API dollar cost and latency (ms) for Exp 1 paid enrichment tools."""

    costs_usd: dict[str, float] = field(
        default_factory=lambda: {
            "check_card_velocity": 0.05,
            "check_email_domain_graph": 0.08,
            "check_device_identity": 0.12,
        }
    )
    latencies_ms: dict[str, float] = field(
        default_factory=lambda: {
            "check_card_velocity": 25.0,
            "check_email_domain_graph": 40.0,
            "check_device_identity": 60.0,
        }
    )
    duplicate_call_penalty: float = 0.25
    cost_reward_weight: float = 2.0
    latency_reward_weight: float = 0.001


@dataclass(frozen=True)
class ProjectConfig:
    """Top-level configuration aggregating all pipeline stages."""

    splits: SplitConfig = field(default_factory=SplitConfig)
    router: RouterConfig = field(default_factory=RouterConfig)
    rewards: RewardConfig = field(default_factory=RewardConfig)
    afa_costs: AFAToolCostConfig = field(default_factory=AFAToolCostConfig)
    random_seed: int = 42
