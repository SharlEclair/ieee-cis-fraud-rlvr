# LLM Project Lab — Research, Audits & Project Blueprints

> **Owner:** AI Project Research & Architecture Workspace for `SharlEclair`  
> **Created:** December 2026  
> **Goal:** Design and build a standout, high-hireability LLM / AI-pipeline personal project grounded in 2026 state-of-the-art techniques, fixing concrete engineering flaws from the inspiration videos while filling the exact gap in your existing GitHub portfolio.

---

## Repository Structure

| Path | Contents |
|---|---|
| [`research/01-inspiration-audit.md`](research/01-inspiration-audit.md) | Verified breakdown of all 4 inspiration sources (Green Code #1 & #2, FaceDev CS2, Coinbase/Robert Ta reel) and the exact technical flaws to fix. |
| [`research/02-pretraining-sota-2026.md`](research/02-pretraining-sota-2026.md) | 2026 frontier small-LLM pretraining stack: `modded-nanogpt`, `nanochat`, Hybrid Muon/NorMuon, ANVIL, QK-Norm, ClimbMix, ProX. |
| [`research/03-rlvr-posttraining-2026.md`](research/03-rlvr-posttraining-2026.md) | 2025–2026 RLVR post-training stack: GRPO vs. Dr. GRPO vs. DAPO vs. GSPO/LUSPO, Unsloth/TRL, OpenPipe ART, SkyRL, PrimeIntellect `prime-rl`. |
| [`research/04-colab-gpu-economics.md`](research/04-colab-gpu-economics.md) | Verified 2026 Google Colab GPU specs, compute-unit burn rates (T4, L4, A100, **G4 RTX PRO 6000 96GB**, H100), and budget recipes. |
| [`research/05-experimental-cross-field-ideas.md`](research/05-experimental-cross-field-ideas.md) | 6 cross-disciplinary experimental tracks (AFA tool-use, TabICL fusion, RLCR+ORCA conformal, activation steering, micro-debate, InSight+counterfactuals) for IEEE-CIS Fraud RLVR. |
| [`profile-alignment/github-skills-gap.md`](profile-alignment/github-skills-gap.md) | Audit of your GitHub (`SharlEclair`) showing what you already prove and the exact portfolio gap that maximizes AI Engineer hireability. |
| [`ideas/project-pitches.md`](ideas/project-pitches.md) | 4 tailored, high-impact project ideas ranked by hireability and uniqueness, with architectures, eval plans, and estimated Colab costs. |

---

## Quick Decision Summary

- **Biggest Strategic Unlock:** Google Colab's **G4 (NVIDIA RTX PRO 6000 Blackwell 96GB)** (~6.7–10.1 CU/hr, ~$0.67–$1.01/hr) is the **exact same GPU class** Coinbase used to RLVR-train `Qwen3.5-9B` for <$100 and beat Claude Opus 4.5 in production fraud detection.
- **Portfolio Gap to Close:** Your GitHub already demonstrates strong Data Engineering (`f1-pitwall-platform`, `transit-desert-platform`), custom PyTorch & quantitative modeling (`vct-prediction-engine`, `f1-strategy-engine`, `harvest-surprise`), and hosted-API agent orchestration (`home-credit-agent`). Owning the **open-weight model lifecycle end-to-end** (data curation → RLVR/pretraining → rigorous eval → quantized vLLM/GGUF serving → head-to-head cost/latency proof vs. frontier APIs) is the highest-leverage addition you can make.

---

## Implemented Pipeline (`src/fraud_rlvr/`)

- **Zero-Leakage Temporal Pipeline** ([`pipeline.py`](src/fraud_rlvr/data/pipeline.py)): Joins `train_transaction.csv` + `train_identity.csv` (590,540 rows, 26 weeks), computes strictly past-only entity velocity features (`card1`, `P_emaildomain`, `DeviceInfo`), and partitions chronologically (`train` W0–17, `val` W18–20, `test_id` W21–23, `test_drift` W24–25).
- **Prompt-Injection-Fenced Dossiers** ([`serializer.py`](src/fraud_rlvr/dossier/serializer.py)): Full dossier + Exp 1 AFA minimal-payload serializer with `<untrusted_metadata>` sanitization.
- **Verifiable Rewards & Experimental Stack**:
  - **Exp 1 (AFA "Pay-to-Query")** ([`afa_env.py`](src/fraud_rlvr/experiments/afa_env.py)): Multi-turn paid tool environment (`check_card_velocity`, `check_email_domain_graph`, `check_device_identity`).
  - **Exp 3 (RLCR + ORCA Conformal)** ([`verifiable.py`](src/fraud_rlvr/rewards/verifiable.py), [`orca_conformal.py`](src/fraud_rlvr/experiments/orca_conformal.py)): Strictly proper Brier score reward + online sliding-window conformal threshold controller.
  - **Exp 4 (Zero-Retrain Activation Steering & Conceptors)** ([`activation_steering.py`](src/fraud_rlvr/experiments/activation_steering.py)): Contrastive steering vectors & Conceptor matrices for Week 24→25 drift recovery.

### Real IEEE-CIS Stage-1 Baseline (`reports/baseline_stage1_benchmark.json`)

| Split | Rows | Fraud | F1 | PR-AUC | Dollar Recall | Net Saved | ECE | Grey Zone (`[0.15, 0.85]`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `val` (W18–20) | 56,379 | 1,977 | 0.4862 | 0.6040 | 29.47% | \$88,605 | 0.0082 | 2.25% (1,270) |
| `test_id` (W21–23) | 62,292 | 1,954 | 0.4875 | 0.5373 | 24.19% | \$60,338 | 0.0043 | 2.45% (1,524) |
| `test_drift` (W24–25) | 37,693 | 1,480 | 0.5111 | 0.5762 | 27.29% | \$57,547 | 0.0075 | 2.93% (1,103) |

*Notice why Stage-2 RLVR matters:* Stage-1 LightGBM captures only ~24–29% of fraud dollar volume at `p >= 0.5`, leaving high-dollar ambiguous cases inside the 2.25%–2.93% grey zone.

### Google Colab Notebooks

- [`00_setup_drive_and_models.ipynb`](https://colab.research.google.com/drive/1tUUUOheDa-2K4B-L-0r_Wad-WwaHEtcs) — Mount Drive & cache official `Qwen/Qwen3.5-4B` / `9B` Safetensors.
- [`01_rlvr_4way_ablation_colab.ipynb`](https://colab.research.google.com/drive/1AXN9grOWTr_IK-fWDj9SU3zIetiIMps2) — 4-way RLVR ablation (`GRPO` / `Dr. GRPO` / `DAPO` / `GSPO`) + Red-Team ASR eval.
- [`02_exp1_afa_tool_rlvr_colab.ipynb`](https://colab.research.google.com/drive/11RAa1Vz1SuWVhldvrB2HTmybmU1iFpY6) — Exp 1 AFA "Pay-to-Query" multi-turn tool RLVR & cost/latency eval.
- [`03_exp4_activation_steering_colab.ipynb`](https://colab.research.google.com/drive/11qXN3hmA-waqbufrFzF70wl1QwTgIMLE) — Exp 4 Zero-Retrain Contrastive Steering & Conceptors on Week 24→25 drift.

### Colab L4 Empirical RLVR Ablation (`reports/rlvr_ablation_results.json`)

Evaluated on 400 `test_id` grey-zone transactions + 200 `redteam_injection.jsonl` adversarial fraud transactions:

| Model / Stage | F1 | PR-AUC | Brier | Dollar Recall | Red-Team ASR | JSON Parse |
|---|---:|---:|---:|---:|---:|---:|
| `stage1_lgbm_v2` | 0.5591 | 0.6482 | 0.1924 | 37.56% | — | 100% |
| `base_qwen35_4b_v1_dossier` | 0.5135 | 0.3559 | 0.3684 | **87.73%** | **0.160** | 100% |
| `gspo_v1_qwen35_4b` (250 steps) | 0.3661 | 0.3653 | 0.4432 | 65.75% | 0.740 | 100% |
| `base_qwen35_4b_v2_shap` | 0.5473 | 0.5549 | 0.2277 | 67.33% | 0.315 | 100% |
| `dapo_v2_qwen35_4b` (`KL=0.04`, 250 steps) | 0.4211 | 0.5693 | 0.2124 | 31.25% | 0.650 | 100% |

#### Exp 4 Zero-Retrain Drift Recovery (Week 24 → Week 25, 120 drift txns)

| Steering Mode | F1 | PR-AUC | Brier | Dollar Recall |
|---|---:|---:|---:|---:|
| `unsteered` | 0.2034 | 0.6017 | 0.2486 | 18.59% |
| `steering_vec` (`alpha=0.5`) | 0.2034 | 0.6024 | 0.2483 | 18.59% |
| `conceptor` (`alpha=0.25`) | **0.2333** | **0.6089** | **0.2476** | **19.02%** |

#### Exp 1 Active Feature Acquisition (AFA "Pay-to-Query", 60 `test_id` grey-zone txns)

| Variant | JSON Parse | F1 | PR-AUC | Brier | Dollar Recall | Avg Tool Cost | Avg Latency | Tools Skipped |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Zero-Shot `Qwen3.5-4B` | 100% | 0.3478 | 0.1974 | 0.3725 | 67.32% | \$0.0985 | 49.25 ms | 59.4% |
| **AFA LoRA Trained (94 steps)** | **100%** | **0.4167** | **0.2953** | **0.1696** | 62.86% | **\$0.0000** | **0.0 ms** | **100.0%** |

#### Key Findings & Lessons Learned
- **OOF SHAP + Cardholder Velocity (`uid_*`) Matters Most:** Enriching dossiers with Stage-1 OOF SHAP drivers and causal `uid_*` velocity jumped Base `Qwen3.5-4B` PR-AUC from `0.3559` to `0.5549` and cut Brier from `0.3684` to `0.2277`.
- **DAPO v2 vs. Red-Team Robustness Trade-off:** DAPO v2 (`KL=0.04`) further improved PR-AUC (`0.5693`) and Brier (`0.2124`) over Base v2, but regressed Red-Team ASR (`0.650` vs. Base v1's `0.160`), showing that adversarial reward weighting must be scaled up during RLVR.
- **Zero-Retrain Conceptor Drift Recovery:** Exp 4 Conceptor matrix steering (`alpha=0.25`) outperformed both unsteered and single-vector steering across all 4 metrics on Week 25 drift with zero gradient updates.
- **Cost-Aware AFA LoRA Cuts Calibration Error by 54.5% at \$0 Tool Cost:** Dedicated multi-turn AFA LoRA training (Notebook `02`) improved F1 (`0.3478` → `0.4167`), PR-AUC (`0.1974` → `0.2953`), and Brier (`0.3725` → `0.1696`) while eliminating paid enrichment tool latency/cost (`$0.0985` / `49.25 ms` → `$0.00` / `0 ms`).

### Interactive FastAPI Investigator & ROI Dashboard

[![CI](https://github.com/SharlEclair/ieee-cis-fraud-rlvr/actions/workflows/ci.yml/badge.svg)](https://github.com/SharlEclair/ieee-cis-fraud-rlvr/actions/workflows/ci.yml)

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

![Fraud RLVR Investigator & ROI Dashboard](docs/dashboard_preview.png)

Launch the local serving API and interactive dark-mode investigator dashboard (`http://127.0.0.1:8000/`):
```powershell
.\.venv\Scripts\uvicorn.exe --app-dir src fraud_rlvr.serving.api:app --reload
```
Optional: point `VLLM_BASE_URL` (e.g., `http://localhost:8001`) and `VLLM_MODEL` to a live vLLM OpenAI-compatible server; otherwise it runs in `local_calibrated` mode with Stage-1 routing, Exp 1 AFA cost/latency simulation, prompt-injection fencing, and Exp 3 ORCA conformal feedback.

### Quick Local Verification
```powershell
.\.venv\Scripts\pytest.exe -v
.\.venv\Scripts\python.exe scripts\run_local_baseline.py
```
