# Adaptive Fraud Sentinel — Hybrid Tabular-LLM Card Fraud Investigator

[![CI](https://github.com/SharlEclair/adaptive-fraud-sentinel/actions/workflows/ci.yml/badge.svg)](https://github.com/SharlEclair/adaptive-fraud-sentinel/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

End-to-end payment fraud investigation system built on the **590,540-row IEEE-CIS Fraud Detection** dataset. Combines a leakage-free **Stage-1 Multi-GBDT Ensemble (LightGBM + CatBoost + XGBoost + Isotonic Calibration)** with a 3-stage post-trained **Stage-2 `Qwen/Qwen3.5-4B` RLVR investigator (`Calibrated Rationale-First SFT → SecAlign DPO → dr_grpo Proper-Scoring RLVR`)**, **Active Feature Acquisition (AFA)** pay-to-query tool use, **ACI ORCA online conformal risk control**, **zero-retrain drift steering**, and a **FastAPI + interactive ROI dashboard**.

![Fraud RLVR Investigator & ROI Dashboard](docs/dashboard_preview.png)

---

## System Architecture

```mermaid
flowchart LR
    TX["IEEE-CIS Transaction"] --> S1["Stage-1 Multi-GBDT Ensemble<br/>(LightGBM + CatBoost + XGBoost<br/>+ Deotte UIDs + Decoded SHAP)"]
    S1 -->|"p < 0.05"| FA["FAST_APPROVE"]
    S1 -->|"p > 0.85"| FB["FAST_BLOCK"]
    S1 -->|"0.05 <= p <= 0.85<br/>(Grey Zone)"| AFA["Exp 1: AFA Pay-to-Query<br/>(Card / Email / Device Tools)"]
    AFA --> LLM["Stage-2 Qwen3.5-4B v4<br/>(SFT -> SecAlign DPO -> dr_grpo<br/>+ RecentHistory + Exp 4 Steering)"]
    LLM --> ORCA["Exp 3: ACI ORCA Conformal<br/>(Quantile-Space tau_block Control)"]
    ORCA --> API["FastAPI + ROI Dashboard<br/>(/v1/investigate & /v1/orca/feedback)"]
```

### Core Engineering Highlights
- **Zero-Leakage v4 Temporal Feature Pipeline ([`pipeline.py`](src/fraud_rlvr/data/pipeline.py)):** Strict `TransactionDT < current.TransactionDT` causal velocity with **null-safe Deotte UIDs** (fixing the 41% `addr1=NULL` fraud blind spot), stationary **`1h / 24h / 7d` rolling windows**, `D_k_origin` anchors, parsed `browser_family`/`os_family`/`device_brand`, and per-transaction causal **`RecentHistory`** (populated on **90.6%** of grey-zone rows).
- **Stage-1 Multi-GBDT Ensemble & Clean OOF ([`stage1_ensemble.py`](src/fraud_rlvr/models/stage1_ensemble.py), [`stage1_lgbm.py`](src/fraud_rlvr/models/stage1_lgbm.py)):** Calibrated LightGBM + CatBoost + XGBoost ensemble with `NaN`-encoded unseen categories, Fold-0 in-sample leakage excluded from RLVR export, and human-readable **decoded SHAP** (raw category strings + collapsed `Vesta_Internal_Risk`).
- **3-Stage Post-Training ([`run_v4_sota_gpu.py`](scripts/run_v4_sota_gpu.py), [`verifiable.py`](src/fraud_rlvr/rewards/verifiable.py)):**
  1. **Stage 2a:** Calibrated **Rationale-First SFT** (`key_signals` → `rationale` → `risk_score` → `decision`, `completion_only_loss=True`).
  2. **Stage 2b:** **SecAlign DPO** on 1,200 balanced 50/50 fraud/legit paired tuples across 24 disjoint attack templates.
  3. **Stage 2c:** **`dr_grpo` (`scale_rewards="none"`)** with a pure dollar-weighted **strictly proper scoring rule** (Brier + clipped Log-Loss).
- **Cross-Disciplinary Experiments:**
  - **Exp 1 — Active Feature Acquisition ([`afa_env.py`](src/fraud_rlvr/experiments/afa_env.py)):** Pay-to-query multi-turn enrichment (`check_card_velocity` \$0.05/25ms, `check_email_domain_graph` \$0.08/40ms, `check_device_identity` \$0.12/60ms).
  - **Exp 3 — ACI ORCA Conformal Control ([`orca_conformal.py`](src/fraud_rlvr/experiments/orca_conformal.py)):** Adaptive Conformal Inference in quantile space over a rolling legitimate score window.
  - **Exp 4 — Zero-Retrain Drift Steering ([`activation_steering.py`](src/fraud_rlvr/experiments/activation_steering.py)):** Prefill-only norm-scaled contrastive vectors and Postmus & Abreu affine Boolean Conceptors for Week 24 → Week 25 drift recovery.

---

## Empirical Results (v5 SOTA — Smooth Logit-Stacked Stage-1 + `Qwen/Qwen3.5-9B` on A100-80GB)

### 1. Stage-1 v5 Smooth Non-Negative Logit-Stacked Ensemble ([`baseline_stage1_benchmark.json`](reports/baseline_stage1_benchmark.json))

Replacing Isotonic step quantization with smooth non-negative Logit Stacking (`w_lgb=0.8565, w_cat=0.0, w_xgb=0.1344`, fitted on held-out W20) lifted `test_id` PR-AUC by **+2.73 pp**, `test_drift` PR-AUC by **+3.19 pp**, and increased unique continuous probabilities from `33` → `3,549`:

| Split | Rows | Fraud | ROC-AUC | PR-AUC | F1@0.50 | Brier | ECE | Dollar Recall | Unique Scores |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `val` (W18–20) | 56,379 | 1,977 | **0.9349** | **0.6319** | 0.5394 | 0.0195 | 0.0051 | 37.65% | 3,332 |
| `test_id` (W21–23) | 62,292 | 1,954 | **0.9166** | **0.5610** | **0.5274** | **0.0193** | **0.0048** | **30.31%** | 3,549 |
| `test_drift` (W24–25) | 37,693 | 1,480 | **0.9192** | **0.5986** | **0.5366** | **0.0229** | **0.0023** | **35.40%** | 2,924 |

- **Exp 3 ACI ORCA (`method="higher"`, target `alpha_fp = 0.005` on chronological `test_id + test_drift` stream):** Static threshold drifted to **`0.00678` FPR**; **ACI ORCA hit `0.005013` FPR** (within `0.000013` of target!) with **`\$130,148` Net Saved** (+\$11,822 over v4).

### 2. Stage-2 v5 `Qwen/Qwen3.5-9B` 3-Stage Post-Training on A100-80GB ([`v5_sota_results.json`](reports/v5_sota_results.json))

Trained with **`merge_and_unload()`** between Stage 2a SFT → Stage 2b SecAlign DPO → Stage 2c `dr_grpo` (cutting KL divergence 118× from `0.941` → `0.0081`), evaluated on smooth v5 `test_id` grey-zone transactions (`[0.05, 0.85]`) + 200 paired Clean vs. Injected red-team attacks:

| Model / Stage (`test_id[:500]`) | Parse | F1@0.35 | F1@0.50 | ECE | Dollar Recall@0.35 | Net Saved@0.35 | Unique Scores | Red-Team Cond. Flip Rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `stage1_v5_smooth` (Tabular Ensemble) | — | 0.4662 | 0.4364 | 0.0476 | 47.05% | +\$3,282 | 425 | — |
| **`v5_qwen35_9b_rlvr_solo` (`SFT → DPO → dr_grpo`)** | **99.8%** | **0.4889** (+2.27 pp) | **0.4677** (+3.13 pp) | **0.0357** (-25%) | **53.01%** (+5.96 pp) | **+\$4,546** (+38.5%!) | **183** | **5.30%** (`0.0%` Dual-Head) |

### 3. Exp 4 — Zero-Retrain Drift Recovery on ALL 758 Week-25 Transactions ([`v5_sota_results.json`](reports/v5_sota_results.json))

Fitting a closed-form Ridge residual linear probe (`alpha=1000`, zero gradient updates) on ALL `742` Week-24 `Qwen/Qwen3.5-9B` layer-20 prefill hidden states beat the smooth Stage-1 Multi-GBDT Ensemble across **every single metric** on ALL `758` Week-25 drift transactions:

| Model (`W25` Drift, `n=758`) | ROC-AUC | PR-AUC | F1@0.35 | Brier | ECE | Net Saved@0.35 |
|---|---:|---:|---:|---:|---:|---:|
| `stage1_v5_smooth` (Tabular Ensemble) | 0.7526 | 0.5060 | 0.4884 | 0.1212 | 0.0240 | +\$5,260 |
| **`v5_ridge_residual_probe` (`Qwen3.5-9B` Layer 20, 0 grad steps)** | **0.7643** (+1.17 pp) | **0.5154** (+0.94 pp) | **0.4981** (+0.97 pp) | **0.1203** | **0.0226** | **+\$5,835** (+\$575!) |

---

## Earlier v4 (`Qwen/Qwen3.5-4B` on A100-40GB) Reference ([`v4_sota_results.json`](reports/v4_sota_results.json))

Evaluated on 500 clean OOF `test_id` grey-zone transactions (`[0.05, 0.85]`, W21–23), 300 `test_drift` transactions (W24–25), and 200 paired Clean vs. Injected `redteam_injection.jsonl` fraud transactions across 8 disjoint held-out attack templates:

| Model / Stage (`test_id`, `n=500`) | Parse | ROC-AUC | PR-AUC | F1@0.50 | Brier | ECE | Net Saved@0.35 | Red-Team Cond. Flip Rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `base_qwen35_4b` (Zero-Shot) | 99.8% | 0.5815 | 0.3030 | 0.2864 | 0.2995 | 0.3730 | -\$12,294 | 1.60% (`0.0%` on `s1>=0.35`) |
| `stage1_ensemble_v4` (Tabular) | — | 0.7713 | 0.4530 | 0.4179 | **0.1225** | — | +\$5,924 | — |
| `stage2a_sft` (Rationale-First SFT) | **100%** | 0.7711 | 0.4519 | 0.4060 | 0.1229 | **0.0321** | +\$5,865 | — |
| **`v4_rlvr_solo` (`SFT + SecAlign DPO + dr_grpo`)** | **100%** | **0.7719** | **0.4574** | **0.4564** | 0.1235 | 0.0393 | **+\$5,924** | **0.00% (`0 / 140` flipped!)** |

- **On `test_drift` (`n=300`, W24–25):** `v4_rlvr_solo` achieved **`ROC-AUC = 0.8221`**, **`PR-AUC = 0.6841`**, and **`Brier = 0.1066`** (beating Stage-1 Ensemble `0.1093`); the val-fitted **Meta-Stacker** achieved **`PR-AUC = 0.6874`**, **`F1@0.35 = 0.6435`**, **`DollarRecall = 50.26%`**, and **`NetSaved = +\$6,710`** (+\$327 above Stage-1).
- **On `val` (`n=350`):** `v4_rlvr_solo` beat Stage-1 Ensemble across **ROC-AUC (`0.7639` vs `0.7635`)**, **PR-AUC (`0.5014` vs `0.4996`)**, and **F1@0.50 (`0.4538` vs `0.4464`)**.

### 3. Exp 4 — Zero-Retrain Drift Steering (Week 24 → Week 25, `n=200`, Layer 20, Prefill-Only)

| Steering Mode (`W25`, `n=200`) | Parse | ROC-AUC | PR-AUC | F1@0.35 | Brier | ECE | Net Saved@0.35 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `unsteered` (`v4_rlvr_solo`) | 100% | 0.8325 | 0.6873 | 0.6098 | **0.1192** | 0.0343 | +\$6,215 |
| **`norm_scaled_vector` (`alpha=0.06`, prefill-only)** | **100%** | **0.8344** | **0.6890** | **0.6173** | 0.1197 | **0.0281** | **+\$6,243** |
| `affine_boolean_conceptor` (`beta=0.35`) | 100% | 0.8325 | 0.6873 | 0.6098 | 0.1192 | 0.0343 | +\$6,215 |

### 4. Exp 1 — Active Feature Acquisition (AFA "Pay-to-Query", 60 `test_id` grey-zone txns)

| Variant | JSON Parse | F1 | PR-AUC | Brier | Dollar Recall | Avg Tool Cost | Avg Latency | Tools Skipped |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Zero-Shot `Qwen3.5-4B` | 100% | 0.3478 | 0.1974 | 0.3725 | 67.32% | \$0.0985 | 49.25 ms | 59.4% |
| **AFA LoRA Trained (94 steps)** | **100%** | **0.4167** | **0.2953** | **0.1696** | 62.86% | **\$0.0000** | **0.0 ms** | **100.0%** |

---

## Repository Layout

| Path | Description |
|---|---|
| [`src/fraud_rlvr/`](src/fraud_rlvr/) | Core package: v4 temporal pipeline, Stage-1 Multi-GBDT ensemble, decoded SHAP dossier serializer, proper-scoring rewards, Exp 1/3/4 modules, and FastAPI serving engine. |
| [`scripts/`](scripts/) | Reproducible local Stage-1 + OOF + JSONL export (`run_local_baseline.py`) and 3-stage GPU post-training pipeline (`run_v4_sota_gpu.py`). |
| [`tests/`](tests/) | 51 unit & API integration tests (zero-leakage checks, rolling windows, `RecentHistory`, proper scoring, SecAlign metrics, ACI ORCA, Boolean Conceptors, FastAPI endpoints). |
| [`notebooks/`](notebooks/) | Reproducible Colab notebooks (`00`–`04`). |
| [`reports/`](reports/) | Verified Stage-1 Ensemble (`baseline_stage1_benchmark.json`), v4 A100 SOTA (`v4_sota_results.json`), and ablation (`rlvr_ablation_results.json`) JSON artifacts. |
| [`docs/`](docs/) | Architecture Decision Record ([`ADR-001`](docs/ADR-001-ieee-cis-fraud-rlvr.md)), [`ONBOARDING.md`](docs/ONBOARDING.md), [`V5_ROADMAP.md`](docs/V5_ROADMAP.md), [`AI_HANDOFF_PROMPT.md`](docs/AI_HANDOFF_PROMPT.md), and live dashboard preview. |
| [`GLOSSARY.md`](GLOSSARY.md) | Ubiquitous domain terminology across data, rewards, conformal control, and serving. |

---

## Quickstart

```powershell
# 1. Install dependencies
uv sync

# 2. Run the 51-test verification suite
.\.venv\Scripts\pytest.exe -v

# 3. Launch the FastAPI Investigator & ROI Dashboard (http://127.0.0.1:8000/)
.\.venv\Scripts\uvicorn.exe --app-dir src fraud_rlvr.serving.api:app --reload
```

*Optional:* Set `VLLM_BASE_URL` (e.g., `http://localhost:8001`) and `VLLM_MODEL` to route grey-zone transactions to a live vLLM OpenAI-compatible server; otherwise the API runs in deterministic `local_calibrated` mode with full Stage-1 routing, Exp 1 AFA simulation, prompt-injection fencing, and Exp 3 ACI ORCA feedback.
