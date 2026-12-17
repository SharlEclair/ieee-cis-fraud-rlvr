# ADR-001: IEEE-CIS Fraud RLVR Architecture & Experimental Stack

- **Status:** Accepted
- **Date:** 2026-12-18

## Context
We want to build an industry-grade, reproducible open-weight Fraud RLVR pipeline (inspired by Coinbase's *"Owning Intelligence"* architecture) paired with novel cross-disciplinary ML techniques that go beyond standard supervised fine-tuning or vanilla GRPO.

## Decisions

1. **Dataset & Strict Temporal Splits (`IEEE-CIS`)**
   - Use the full Kaggle IEEE-CIS dataset (`590,540` rows, `26` weeks, `$79.74M` volume, `$3.08M` fraud).
   - Partition strictly by `week = (TransactionDT - 86400) // (7 * 86400)`:
     - `train`: Weeks `0–17`
     - `val`: Weeks `18–20`
     - `test_id`: Weeks `21–23`
     - `test_drift`: Weeks `24–25` (held-out distribution-shift test; Week 25 fraud rate spikes to `4.21%` / `$129.9k`).
   - Compute all entity velocity features strictly **past-only** over the sorted timeline before splitting, ensuring zero future leakage.

2. **Two-Stage Cascade Architecture**
   - **Stage 1 (`LightGBM` Router):** Fast tabular baseline trained on `train` (early-stopped on `val`) routes obvious approvals (`p < 0.15`) and obvious blocks (`p > 0.85`), sending ambiguous `GREY_ZONE` transactions (`[0.15, 0.85]`) to the RLVR LLM.
   - **Stage 2 (`Qwen/Qwen3.5-4B` -> `Qwen/Qwen3.5-9B` RLVR):** Always initialize RLVR from official Safetensors weights (never GGUFs or unofficial uncensored fine-tunes) cached on Google Drive.

3. **Selected Experimental Stack (A/B Tested Against Baseline)**
   - **Exp 1 (AFA "Pay-to-Query" Tool RLVR):** Minimal checkout payload + 3 paid enrichment tools (`check_card_velocity`, `check_email_domain_graph`, `check_device_identity`) with reward `Net Dollar Saved - Tool Cost - Latency Penalty`.
   - **Exp 3 (RLCR Proper Scoring + ORCA Online Conformal Risk Control):** Brier proper scoring rule in the RLVR reward + online sliding-window conformal threshold controller for distribution-shift FPR guarantees.
   - **Exp 4 (Zero-Retrain Activation Steering & Conceptors):** Contrastive residual-stream steering vector and affine Conceptor projection computed from ~50–100 Week 24 errors and applied zero-retrain on Week 25 drift.
   - **Security:** Prompt-injection fencing (`<untrusted_metadata>`) + 200-sample red-team ASR benchmark.

## Consequences
- Every component is modular, pure-Python/Polars testable locally via `pytest`, and runnable on Colab (L4/A100/G4 96GB) with Google Drive caching.
