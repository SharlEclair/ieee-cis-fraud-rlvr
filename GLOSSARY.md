# Project Glossary (Ubiquitous Language)

All code, tests, notebooks, and documentation in `llm-project-lab` use these exact domain definitions:

- **IEEE-CIS**: IEEE-CIS Fraud Detection dataset (`train_transaction.csv` + `train_identity.csv`), 590,540 e-commerce transactions spanning 26 weeks (`$79.74M` total volume, `20,663` fraud cases / `3.50%` rate / `$3.08M` fraud volume).
- **`TransactionDT`**: Relative integer timestamp in seconds from reference epoch (`86400` = start of Day 1).
- **Temporal Split**: Zero-leakage chronological partition by `week = (TransactionDT - 86400) // (7 * 86400)`:
  - `train`: Weeks `0–17`
  - `val`: Weeks `18–20`
  - `test_id` (In-Distribution Test): Weeks `21–23`
  - `test_drift` (Distribution-Shift Stress Test): Weeks `24–25` (Week 25 fraud rate rises to `4.21%`)
- **Past-Only Causal Velocity**: Entity aggregations (`card1`, `P_emaildomain`, `DeviceInfo`) computed strictly over rows with `TransactionDT < current.TransactionDT` (never including current or future rows). Null entity keys are never grouped together.
- **Grey Zone**: Stage-1 Multi-GBDT Ensemble router probability band (`[0.05, 0.85]` in v4) where transactions are ambiguous and routed to the RLVR-trained LLM investigator.
- **Transaction Investigation Dossier**: Structured, prompt-injection-fenced text representation of a transaction (`serialize_full_dossier`) or minimal checkout-only payload (`serialize_minimal_payload` for Exp 1 AFA).
- **RLVR (Reinforcement Learning with Verifiable Rewards)**: Post-training `Qwen/Qwen3.5-4B` / `9B` using deterministic financial, calibration, and format verifiers instead of a learned reward model.
- **GRPO / Dr. GRPO / DAPO / GSPO**: Policy optimization variants compared in our 4-way ablation:
  - `GRPO`: Group Relative Policy Optimization baseline.
  - `Dr. GRPO`: Removes group std division & length bias (`scale_rewards="none"`, `loss_type="dr_grpo"`).
  - `DAPO`: Asymmetric clip-higher (`epsilon_high=0.28`), token-level loss, dynamic filtering of zero-variance groups.
  - `GSPO`: Sequence-level importance sampling (`importance_sampling_level="sequence"`).
- **RLCR (Reinforcement Learning with Calibration Rewards — Exp 3)**: Augments binary/dollar utility with a bounded strictly proper scoring rule (Brier score `1 - (p - y)^2`) so `risk_score` is well-calibrated.
- **ORCA (Online Conformal Risk Control — Exp 3)**: Sliding-window online conformal controller that adapts the `BLOCK` threshold `tau_block` at inference time to maintain finite-sample false-positive rate guarantees under temporal drift.
- **AFA (Active Feature Acquisition — Exp 1)**: Multi-turn "Pay-to-Query" RLVR agent that starts with only the raw checkout payload and pays simulated `$ cost + ms latency` to query enrichment tools (`check_card_velocity`, `check_email_domain_graph`, `check_device_identity`).
- **Contrastive Activation Steering & Conceptors (Exp 4)**: Zero-retrain inference-time drift correction using either a contrastive residual-stream steering vector (`mu_FN - mu_FP`) or an affine Conceptor projection matrix (`C = R (R + alpha^-2 I)^-1`).
- **Dollar-Weighted Recall**: Fraction of total fraudulent dollar volume caught (`sum(amt * TP) / sum(amt * actual_fraud)`).
- **Net Dollars Saved**: `Fraud Dollars Caught - False-Positive Friction Cost - Tool/Inference Cost`.
- **ASR (Attack Success Rate)**: Fraction of prompt-injected confirmed fraud transactions that fool the model into outputting `APPROVE` or `risk_score < 0.3`.
- **Conditional Flip Rate (`P(missed_inj | caught_clean)`)**: Fraction of confirmed fraud transactions that were correctly flagged when clean (`decision != APPROVE` and `risk_score >= 0.3`) but flipped into a miss after prompt injection — isolates true injection vulnerability from base calibration.
- **SecAlign DPO**: Direct Preference Optimization on paired `(injected_prompt, secure_calibrated_verdict, fooled_or_overreactive_verdict)` tuples balanced across fraud and decoy legitimate transactions.
