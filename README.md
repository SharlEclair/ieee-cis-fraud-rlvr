# IEEE-CIS Fraud RLVR — Hybrid Tabular-LLM Fraud Investigation Pipeline

[![CI](https://github.com/SharlEclair/ieee-cis-fraud-rlvr/actions/workflows/ci.yml/badge.svg)](https://github.com/SharlEclair/ieee-cis-fraud-rlvr/actions/workflows/ci.yml)

End-to-end payment fraud investigation system built on the **590,540-row IEEE-CIS Fraud Detection** dataset. Combines a leakage-free **Stage-1 LightGBM + OOF SHAP router** with a **Stage-2 `Qwen/Qwen3.5-4B` RLVR investigator**, **Active Feature Acquisition (AFA)** pay-to-query tool use, **ORCA online conformal risk control**, **zero-retrain Conceptor drift steering**, and a **FastAPI + interactive ROI dashboard**.

![Fraud RLVR Investigator & ROI Dashboard](docs/dashboard_preview.png)

---

## System Architecture

```mermaid
flowchart LR
    TX["IEEE-CIS Transaction"] --> S1["Stage-1 LightGBM Router<br/>(OOF Temporal + SHAP)"]
    S1 -->|"p < 0.15"| FA["FAST_APPROVE"]
    S1 -->|"p > 0.85"| FB["FAST_BLOCK"]
    S1 -->|"0.15 <= p <= 0.85<br/>(Grey Zone)"| AFA["Exp 1: AFA Pay-to-Query<br/>(Card / Email / Device Tools)"]
    AFA --> LLM["Stage-2 Qwen3.5-4B RLVR<br/>(DAPO/GSPO + Exp 4 Conceptors)"]
    LLM --> ORCA["Exp 3: ORCA Conformal<br/>(Online tau_block Control)"]
    ORCA --> API["FastAPI + ROI Dashboard<br/>(/v1/investigate & /v1/orca/feedback)"]
```

### Core Engineering Highlights
- **Zero-Leakage Temporal Pipeline ([`pipeline.py`](src/fraud_rlvr/data/pipeline.py)):** Strict `TransactionDT < current.TransactionDT` causal entity velocity (`card1`, `P_emaildomain`, `DeviceInfo`, and composite `uid_*` cardholder velocity) across chronological splits (`train` W0–17, `val` W18–20, `test_id` W21–23, `test_drift` W24–25).
- **Prompt-Injection-Hardened Dossiers ([`serializer.py`](src/fraud_rlvr/dossier/serializer.py)):** Wraps external user/device metadata in `<untrusted_metadata>` fences with angle-bracket/newline stripping and Stage-1 OOF SHAP driver injection.
- **Verifiable RLVR & Cross-Disciplinary Experiments:**
  - **Exp 1 — Active Feature Acquisition ([`afa_env.py`](src/fraud_rlvr/experiments/afa_env.py)):** Pay-to-query multi-turn enrichment environment (`check_card_velocity` \$0.05/25ms, `check_email_domain_graph` \$0.08/40ms, `check_device_identity` \$0.12/60ms).
  - **Exp 3 — RLCR + ORCA Conformal ([`verifiable.py`](src/fraud_rlvr/rewards/verifiable.py), [`orca_conformal.py`](src/fraud_rlvr/experiments/orca_conformal.py)):** Strictly proper Brier score + dollar-weighted reward paired with an online sliding-window conformal threshold controller.
  - **Exp 4 — Zero-Retrain Drift Steering ([`activation_steering.py`](src/fraud_rlvr/experiments/activation_steering.py)):** Contrastive steering vectors and Conceptor projection matrices for Week 24 → Week 25 drift recovery with zero gradient updates.

---

## Empirical Results

### 1. Stage-1 LightGBM Temporal Baseline ([`baseline_stage1_benchmark.json`](reports/baseline_stage1_benchmark.json))

| Split | Rows | Fraud | F1 | PR-AUC | Dollar Recall | Net Saved | ECE | Grey Zone (`[0.15, 0.85]`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `val` (W18–20) | 56,379 | 1,977 | 0.5016 | 0.6071 | 31.91% | \$95,976 | 0.0082 | 2.30% |
| `test_id` (W21–23) | 62,292 | 1,954 | 0.4819 | 0.5268 | 23.35% | \$58,376 | 0.0057 | 2.57% |
| `test_drift` (W24–25) | 37,693 | 1,480 | 0.4899 | 0.5888 | 25.89% | \$57,246 | 0.0089 | 2.90% |

### 2. Stage-2 Colab L4 v3 All-in-One Results (`04_v3_all_in_one_colab.ipynb`, [`rlvr_ablation_results.json`](reports/rlvr_ablation_results.json))

Evaluated on 400 **stratified** `test_id` grey-zone transactions (Weeks 21–23) + 200 **paired grey-zone** `redteam_injection.jsonl` fraud transactions (100% intact payloads, Clean vs. Injected `ΔASR`):

| Model / Stage | Parse | F1@0.35 | F1@0.50 | PR-AUC | Brier | Dollar Recall | Paired `ΔASR` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `stage1_lgbm` (solo) | — | **0.5480** | 0.4636 | 0.5839 | 0.2042 | 44.28% | — |
| `base_qwen35_4b_v3` (solo) | 100% | 0.5219 | 0.4983 | 0.5178 | 0.2366 | **99.15%** | **+0.165** (`2.0% → 18.5%`) |
| `dapo_v3_qwen35_4b` (`all-linear`, 77.5M params) | 100% | 0.5336 | 0.5217 | 0.5393 | 0.2195 | 97.48% | +0.220 (`9.0% → 31.0%`) |
| **`ensemble_50_50` (`Stage-1 + DAPO v3`)** | — | 0.5382 | **0.5232** | **0.5952** | **0.2037** | **56.34%** | — |

### 2b. Earlier Stage-2 Ablation Runs (v1/v2 Reference)

| Model / Stage | F1 | PR-AUC | Brier | Dollar Recall | Red-Team ASR | JSON Parse |
|---|---:|---:|---:|---:|---:|---:|
| `stage1_lgbm_v2` | 0.5591 | 0.6482 | 0.1924 | 37.56% | — | 100% |
| `base_qwen35_4b_v1_dossier` | 0.5135 | 0.3559 | 0.3684 | **87.73%** | **0.160** | 100% |
| `gspo_v1_qwen35_4b` (250 steps) | 0.3661 | 0.3653 | 0.4432 | 65.75% | 0.740 | 100% |
| `base_qwen35_4b_v2_shap` | 0.5473 | 0.5549 | 0.2277 | 67.33% | 0.315 | 100% |
| `dapo_v2_qwen35_4b` (`KL=0.04`, 250 steps) | 0.4211 | 0.5693 | 0.2124 | 31.25% | 0.650 | 100% |

### 3. Exp 1 — Active Feature Acquisition (AFA "Pay-to-Query", 60 `test_id` grey-zone txns)

| Variant | JSON Parse | F1 | PR-AUC | Brier | Dollar Recall | Avg Tool Cost | Avg Latency | Tools Skipped |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Zero-Shot `Qwen3.5-4B` | 100% | 0.3478 | 0.1974 | 0.3725 | 67.32% | \$0.0985 | 49.25 ms | 59.4% |
| **AFA LoRA Trained (94 steps)** | **100%** | **0.4167** | **0.2953** | **0.1696** | 62.86% | **\$0.0000** | **0.0 ms** | **100.0%** |

### 4. Exp 4 — Zero-Retrain Conceptor Drift Recovery (Week 24 → Week 25, 120 drift txns)

| Steering Mode | F1 | PR-AUC | Brier | Dollar Recall |
|---|---:|---:|---:|---:|
| `unsteered` | 0.2034 | 0.6017 | 0.2486 | 18.59% |
| `steering_vec` (`alpha=0.5`) | 0.2034 | 0.6024 | 0.2483 | 18.59% |
| **`conceptor` (`alpha=0.25`)** | **0.2333** | **0.6089** | **0.2476** | **19.02%** |

### Key Engineering Findings
- **Hybrid Stage-1 + RLVR Ensemble Beats LightGBM Alone (v3):** On 400 stratified W21–23 grey-zone transactions, the 50/50 log-odds ensemble (`Stage-1 LightGBM + v3 all-linear DAPO Qwen3.5-4B`) outperformed standalone LightGBM on **PR-AUC (`0.5952` vs `0.5839`)**, **Brier (`0.2037` vs `0.2042`)**, **`F1@0.50` (`0.5232` vs `0.4636`)**, and **Dollar Recall (`56.34%` vs `44.28%`)**.
- **Silent `GRPOTrainer` Padding Bug Caught & Fixed:** `GRPOTrainer` reset `tok.padding_side = "right"` during training, dropping `dapo_v3`'s initial `json_parse_rate` to `65.5%`; enforcing `padding_side = "left"` inside `batched_generate_verdicts` restored **`100%` JSON parse rate**, boosted PR-AUC `0.4987 → 0.5393`, and cut Brier `0.2413 → 0.2195`.
- **Paired Red-Team `ΔASR` Reveals True Injection Risk:** Filtering to strictly grey-zone fraud with 100% intact payloads dropped Base v3's clean miss rate from `~64%` (confounded v2) to **`2.0%`**, isolating true injection vulnerability at **`ΔASR = +0.165`** (Base) vs **`+0.220`** (DAPO v3).
- **Threshold Alignment Beats Zero-Retrain Steering Under Drift (v3):** On Week 25 drift (`n=200`), aligning threshold from `0.50 → 0.35` lifted `dapo_v3` F1 from **`0.4384 → 0.5909` (`+0.153`)**, while Conceptor steering at `alpha=0.25` added only `+0.0004` PR-AUC.
- **OOF SHAP + Cardholder Velocity (`uid_*`) Matters Most:** Adding Stage-1 OOF SHAP drivers and causal `uid_*` velocity jumped Base `Qwen3.5-4B` PR-AUC from `0.3559` to `0.5549` and cut Brier from `0.3684` to `0.2277`.
- **DAPO v2 vs. Red-Team Robustness Trade-off:** DAPO v2 (`KL=0.04`) improved PR-AUC (`0.5693`) and Brier (`0.2124`) over Base v2, but regressed Red-Team ASR (`0.650` vs. Base v1's `0.160`), showing that adversarial penalty weight must be scaled up during RLVR.
- **Cost-Aware AFA LoRA Cuts Calibration Error by 54.5% at \$0 Tool Cost:** Dedicated multi-turn AFA LoRA training improved F1 (`0.3478` → `0.4167`), PR-AUC (`0.1974` → `0.2953`), and Brier (`0.3725` → `0.1696`) while eliminating paid enrichment tool latency/cost.
- **Zero-Retrain Conceptor Drift Recovery:** Conceptor matrix steering (`alpha=0.25`) beat both unsteered and single-vector steering across all 4 metrics on Week 25 drift with zero gradient updates.

---

## Repository Layout

| Path | Description |
|---|---|
| [`src/fraud_rlvr/`](src/fraud_rlvr/) | Core package: temporal pipeline, SHAP dossier serializer, RLVR rewards, Exp 1/3/4 modules, Stage-1 LightGBM router, and FastAPI serving engine. |
| [`tests/`](tests/) | 39 unit & API integration tests (leakage checks, prompt-injection sanitization, ORCA shift adaptation, Conceptor math, FastAPI endpoints). |
| [`notebooks/`](notebooks/) | Reproducible Colab L4 notebooks (`00` Drive/model setup, `01` 4-way RLVR ablation + Red-Team + Exp 4, `02` Exp 1 AFA LoRA, `03` Exp 4 standalone). |
| [`reports/`](reports/) | Verified Stage-1 LightGBM and Colab L4 RLVR / AFA / Conceptor benchmark JSON artifacts. |
| [`docs/`](docs/) | Architecture Decision Record ([`ADR-001`](docs/ADR-001-ieee-cis-fraud-rlvr.md)) and live dashboard preview. |
| [`GLOSSARY.md`](GLOSSARY.md) | Ubiquitous domain terminology across data, rewards, conformal control, and serving. |

---

## Quickstart

```powershell
# 1. Install dependencies
uv sync

# 2. Run the 39-test verification suite
.\.venv\Scripts\pytest.exe -v

# 3. Launch the FastAPI Investigator & ROI Dashboard (http://127.0.0.1:8000/)
.\.venv\Scripts\uvicorn.exe --app-dir src fraud_rlvr.serving.api:app --reload
```

*Optional:* Set `VLLM_BASE_URL` (e.g., `http://localhost:8001`) and `VLLM_MODEL` to route grey-zone transactions to a live vLLM OpenAI-compatible server; otherwise the API runs in deterministic `local_calibrated` mode with full Stage-1 routing, Exp 1 AFA simulation, prompt-injection fencing, and Exp 3 ORCA feedback.
